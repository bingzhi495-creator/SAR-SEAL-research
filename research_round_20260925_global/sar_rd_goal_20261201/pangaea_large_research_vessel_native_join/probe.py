"""Check selected public civil research-vessel position tables against native SAR parent scenes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import runpy
from statistics import median
import time

from bs4 import BeautifulSoup
import requests
from shapely.geometry import Point


BASE = Path(__file__).resolve().parent
COMMON = runpy.run_path(str(BASE.parent / "pangaea_northern_civil_navigation_join" / "probe.py"))
FLEET = ("Meteor (1986)", "Maria S. Merian", "Polarstern", "Pelagia")
PAIRS = (
    ("969381", "C1E0"), ("987133", "5996"), ("972821", "C1E0"), ("982615", "2AE9"),
    ("975265", "2AE9"), ("982283", "2AE9"), ("982602", "44A7"), ("969140", "C1E0"),
    ("987136", "5996"), ("972619", "D3C7"), ("904054", "2BCB"), ("973865", "D3C7"),
    ("941885", "EB0C"), ("933785", "CAB1"), ("939440", "D14F"), ("963665", "115F"),
    ("940195", "EB0C"), ("931788", "CAB1"), ("987465", "355C"), ("987138", "355C"),
    ("963974", "115F"),
)
PELAGIA_EVENTS = "https://www.pangaea.de/expeditions/events/64PE474"
SOURCE_CAP = 1_000_000


def parse_positions(table_rows):
    locations = []
    for row in table_rows:
        timestamp = datetime.fromisoformat(row["Date/Time"].replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        point = Point(float(row["Longitude"]), float(row["Latitude"]))
        if not -180 <= point.x <= 180 or not -90 <= point.y <= 90:
            raise ValueError("Invalid public table coordinate")
        locations.append((timestamp.astimezone(timezone.utc), point))
    return sorted(locations, key=lambda row: row[0])


def bounded_open(url, limit, **kwargs):
    attempts = []
    for attempt in range(3):
        try:
            body, status = COMMON["public_get"](url, limit, **kwargs)
        except requests.RequestException as exc:
            body = b""
            status = {"query": url, "body_bytes": 0, "status": None, "error": type(exc).__name__}
        attempts.append(status)
        if status["status"] not in (429, 502, 503, 504, None) or attempt == 2:
            return body, status | {"attempts": attempts}
        time.sleep(2 * (attempt + 1))


def source_track(doi):
    body, receipt = bounded_open(COMMON["DOI"] + doi, SOURCE_CAP, params={"format": "textfile"})
    if receipt["status"] != 200 or receipt["capped"]:
        return [], receipt | {"complete_timestamped_table_parsed": False}
    lines = body.decode("utf-8", errors="replace").splitlines()
    required = {"Date/Time", "Latitude", "Longitude"}
    header = next((index for index, line in enumerate(lines) if required.issubset(line.split("\t"))), None)
    if header is None:
        return [], receipt | {"complete_timestamped_table_parsed": False, "problem": "No recognized timestamp/geography header"}
    positions = parse_positions(csv.DictReader(lines[header:], delimiter="\t"))
    spans = [(after[0] - before[0]).total_seconds() for before, after in zip(positions, positions[1:]) if after[0] > before[0]]
    return positions, receipt | {
        "complete_timestamped_table_parsed": bool(positions),
        "position_records": len(positions),
        "median_distinct_position_timestamp_interval_seconds": median(spans) if spans else None,
    }


def check_pelagia(parent, geometry):
    body, receipt = bounded_open(PELAGIA_EVENTS, 100_000)
    if receipt["status"] != 200 or receipt["capped"]:
        return {"public_events_page": receipt, "parsed": False, "parent": parent}
    table = BeautifulSoup(body, "html.parser").find("table")
    column_names = [cell.get_text(strip=True) for cell in table.select("th")]
    rows = [dict(zip(column_names, [cell.get_text(strip=True) for cell in line.select("td")])) for line in table.select("tr") if line.select("td")]
    positions = parse_positions(row for row in rows if row["Date/Time"] and row["Latitude"] and row["Longitude"])
    start, stop, area = geometry
    dates = [(stamp, point) for stamp, point in positions if start.date() <= stamp.date() <= stop.date()]
    return {
        "public_events_page": receipt, "parsed": bool(positions), "parent": parent,
        "expedition_event_rows": len(rows), "events_with_timestamp_field_and_position": len(positions),
        "event_timestamp_fields_at_000000_utc": sum(x[0].hour == x[0].minute == x[0].second == 0 for x in positions),
        "events_with_acquisition_utc_dates": len(dates),
        "same_day_events_in_nominal_parent_footprint": sum(area.covers(point) for _, point in dates),
        "approx_separation_of_nearest_same_day_event_from_nominal_footprint_km": round(min(COMMON["scipy_free_distance_km"](area, p) for _, p in dates), 3) if dates else None,
        "event_time_field_used_for_minute_match": False,
    }


def query(cache):
    candidates, hash_receipts = COMMON["ordinary_parents"](cache)
    short_to_full = {parent[-4:]: parent for parent in candidates}
    if len(short_to_full) != len(candidates):
        raise ValueError("Ambiguous short native-product identifier")
    fleet_receipts = {}
    for vessel in FLEET:
        try:
            _, fleet_receipts[vessel] = COMMON["browse_ship"](vessel, candidates)
        except (RuntimeError, requests.RequestException) as exc:
            fleet_receipts[vessel] = {"index_unresolved": type(exc).__name__}
    registry = {
        (str(row["master_track_doi_suffix"]), parent): (vessel, row["cruise"])
        for vessel, index in fleet_receipts.items() for row in index.get("date_candidate_cruises", [])
        for parent in row["time_matched_regional_parent_names"]
    }

    def pair(job):
        doi, short = job
        parent = short_to_full[short]
        vessel, expedition = registry.get((doi, parent), (None, None))
        positions, receipt = source_track(doi)
        return {
            "doi": doi, "parent": parent, "vessel": vessel, "expedition": expedition,
            "position_table": receipt,
            "paired_measurement": COMMON["exact_window"](positions, *candidates[parent]) if positions else None,
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        reviews = list(pool.map(pair, PAIRS))
    pelagia_parent = short_to_full["D14F"]
    events = check_pelagia(pelagia_parent, candidates[pelagia_parent])
    compared = [row["paired_measurement"] for row in reviews if row["paired_measurement"] is not None]
    receipts = [a for row in reviews for a in row["position_table"]["attempts"]]
    receipts += events["public_events_page"]["attempts"]
    receipts += [row["registry"] for row in fleet_receipts.values() if "registry" in row]
    return {
        "nominal_footprint_not_native_valid_cell_mask": True,
        "ordinary_parent_catalogue_sha256": hash_receipts,
        "dated_expeditions_in_public_registry": {k: v.get("dated_cruises_in_provider_page") for k, v in fleet_receipts.items()},
        "selected_parent_track_pairs": len(reviews), "comparisons": reviews, "pelagia_public_events": events,
        "complete_position_tables": len(compared),
        "position_records_parsed": sum(row["position_table"].get("position_records", 0) for row in reviews),
        "near_time_regardless_geography_positions": sum(p["in_parent_window_plus_minus_3min_regardless_of_geography"] for p in compared),
        "in_nominal_footprint_any_track_day_positions": sum(p["in_parent_footprint_any_track_day"] for p in compared),
        "both_near_time_and_in_nominal_footprint_positions": sum(p["in_parent_window_plus_minus_3min_and_parent_footprint"] for p in compared),
        "exact_time_and_nominal_footprint_positions": sum(p["in_exact_parent_time_and_footprint"] for p in compared),
        "fetched_response_body_bytes_this_run_including_retries": sum(r["body_bytes"] for r in receipts),
        "vessel_census_admitted": False,
        "complete_footprint_reference_admitted": False,
        "independent_full_scene_score": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_catalogue_cache", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(query(args.ordinary_catalogue_cache), indent=2) + "\n", encoding="utf-8")
