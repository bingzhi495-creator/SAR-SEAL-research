"""Join official PANGAEA ship navigation tables to a predeclared public Sentinel-1 scope."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import re
from statistics import median
from urllib.parse import quote, urlsplit

from bs4 import BeautifulSoup
import json
import requests
from shapely.geometry import Point, Polygon, box, shape


REGISTRY = "https://www.pangaea.de/expeditions/bybasis/"
DOI = "https://doi.pangaea.de/10.1594/PANGAEA."
VESSELS = ("Alkor (1990)", "Elisabeth Mann Borgese", "Heincke")
SEARCH_RECTANGLE = (-16.0, 48.0, 32.0, 80.0)
WINDOW = timedelta(minutes=3)


def public_get(url, limit, *, params=None):
    with requests.Session() as client:
        client.auth = lambda request: request
        with client.get(url, params=params, stream=True, timeout=(9, 19), allow_redirects=False) as response:
            body = response.raw.read(limit + 1, decode_content=True)
            receipt = {
                "query": response.url,
                "status": response.status_code,
                "body_bytes": len(body),
                "body_sha256": sha256(body).hexdigest(),
                "capped": len(body) > limit,
            }
            return body[:limit], receipt


def scipy_free_distance_km(area, point):
    from math import cos, radians
    from shapely.ops import transform

    latitude_scale = 111.2
    longitude_scale = latitude_scale * cos(radians(point.y))
    projected = transform(
        lambda x, y: (
            [(value - point.x) * longitude_scale for value in x],
            [(value - point.y) * latitude_scale for value in y],
        ),
        area,
    )
    return projected.distance(Point(0, 0))


def ordinary_parents(directory):
    geometries = {}
    hashes = {}
    for path in sorted(directory.glob("cmr[0-9]*.json")):
        body = path.read_bytes()
        hashes[path.name] = sha256(body).hexdigest()
        for parent, row in json.loads(body).items():
            geometries[parent] = Polygon(row["points"][0]).buffer(0)
    path = directory / "cdse_20250331T094256.json"
    body = path.read_bytes()
    hashes[path.name] = sha256(body).hexdigest()
    for row in json.loads(body)["value"]:
        geometries[row["Name"].removesuffix(".SAFE")] = shape(row["GeoFootprint"])
    if len(geometries) != 145:
        raise ValueError("Ordinary catalogue differs from the validated 145-case scope")
    result = {}
    region = box(*SEARCH_RECTANGLE)
    for parent, geometry in geometries.items():
        if geometry.intersects(region):
            time_codes = re.search(r"_(\d{8}T\d{6})_(\d{8}T\d{6})_", parent).groups()
            start, stop = [
                datetime.strptime(value, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
                for value in time_codes
            ]
            result[parent] = (start, stop, geometry)
    return result, hashes


def browse_ship(vessel, parents):
    url = REGISTRY + quote(vessel, safe="")
    body, receipt = public_get(url, 650_000)
    if receipt["status"] != 200 or receipt["capped"]:
        raise RuntimeError(f"Cannot parse complete PANGAEA expedition index for {vessel}")
    sheet = BeautifulSoup(body, "html.parser")
    candidates = []
    dated_seen = 0
    for element in sheet.find_all("li"):
        text = element.get_text(" ", strip=True)
        dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
        if len(dates) != 2 or not element.select_one('a[href*="/expeditions/events/"]'):
            continue
        dated_seen += 1
        low, high = map(date.fromisoformat, dates)
        pairs = sorted(
            parent for parent, (start, stop, _) in parents.items()
            if low <= stop.date() and start.date() <= high
        )
        if not pairs:
            continue
        doi_candidates = [
            href.removeprefix(DOI)
            for a in element.find_all("a", href=True)
            if (href := a["href"]).startswith(DOI) and "Mastertrack:" in text and href.removeprefix(DOI).isdigit()
        ]
        if len(set(doi_candidates)) > 1:
            raise RuntimeError("Expedition catalogue lists multiple ambiguous track links")
        candidates.append({
            "cruise": text.split(" ", 1)[0].rstrip(":"),
            "registry_start_and_end_days": dates,
            "master_track_doi_suffix": doi_candidates[0] if doi_candidates else None,
            "time_matched_regional_parent_names": pairs,
        })
    return vessel, {"registry": receipt, "dated_cruises_in_provider_page": dated_seen, "date_candidate_cruises": candidates}


def acquire_table(suffix):
    url = DOI + suffix
    body, receipt = public_get(url, 430_000, params={"format": "textfile"})
    if receipt["status"] != 200 or receipt["capped"]:
        return [], receipt | {"complete_timestamped_table_parsed": False, "problem": "HTTP or response cap"}
    lines = body.decode("utf-8", errors="replace").splitlines()
    header = next((index for index, line in enumerate(lines) if line.startswith("Date/Time\tLatitude\tLongitude")), None)
    if header is None:
        return [], receipt | {"complete_timestamped_table_parsed": False, "problem": "No recognized time/latitude/longitude table"}
    locations = []
    for row in csv.DictReader(lines[header:], delimiter="\t"):
        time = datetime.fromisoformat(row["Date/Time"].replace("Z", "+00:00"))
        if time.tzinfo is None:
            time = time.replace(tzinfo=timezone.utc)
        lon, lat = float(row["Longitude"]), float(row["Latitude"])
        if not -180 <= lon <= 180 or not -90 <= lat <= 90:
            raise ValueError("Public table coordinate outside geographic range")
        locations.append((time, Point(lon, lat)))
    locations.sort(key=lambda item: item[0])
    spans = [(a[0] - b[0]).total_seconds() for b, a in zip(locations, locations[1:]) if a[0] > b[0]]
    return locations, receipt | {
        "complete_timestamped_table_parsed": bool(locations),
        "position_records": len(locations),
        "median_distinct_position_timestamp_interval_seconds": median(spans) if spans else None,
    }


def exact_window(locations, start, stop, area):
    date_rows = [(t, p) for t, p in locations if start.date() <= t.date() <= stop.date()]
    in_footprint = [(t, p) for t, p in locations if area.covers(p)]
    near_time = [(t, p) for t, p in locations if start - WINDOW <= t <= stop + WINDOW]
    if date_rows:
        closest_rows = sorted(date_rows, key=lambda item: abs((item[0] - start).total_seconds()))[:2]
        closest_sample = [
            {"time_distance_from_start_seconds": (t - start).total_seconds(),
             "approx_geographic_separation_from_parent_footprint_km": round(scipy_free_distance_km(area, p), 3)}
            for t, p in closest_rows
        ]
    else:
        closest_sample = []
    return {
        "position_records_same_utc_day": len(date_rows),
        "in_parent_footprint_any_track_day": len(in_footprint),
        "in_parent_footprint_same_utc_day": sum(start.date() <= t.date() <= stop.date() for t, _ in in_footprint),
        "in_parent_window_plus_minus_3min_regardless_of_geography": len(near_time),
        "in_parent_window_plus_minus_3min_and_parent_footprint": sum(area.covers(p) for t, p in near_time),
        "in_exact_parent_time_and_footprint": sum(start <= t <= stop for t, _ in in_footprint),
        "nearest_time_gap_s_for_any_in_footprint_position": min(
            (max((start - t).total_seconds(), (t - stop).total_seconds(), 0) for t, _ in in_footprint),
            default=None,
        ),
        "two_same_day_timestamps_closest_to_raw_start": closest_sample,
    }


def batch(task, parents):
    vessel, entry = task
    suffix = entry["master_track_doi_suffix"]
    positions, receipt = acquire_table(suffix)
    results = [
        {"parent": parent} | exact_window(positions, *parents[parent])
        for parent in entry["time_matched_regional_parent_names"]
    ] if positions else []
    return {"vessel_registry": vessel, "expedition": entry["cruise"], "position_table": receipt, "comparisons": results}


def query(cache):
    parents, metadata = ordinary_parents(cache)
    with ThreadPoolExecutor(max_workers=6) as pool:
        fleet = dict(pool.map(lambda vessel: browse_ship(vessel, parents), VESSELS))
        planned = [
            (vessel, row)
            for vessel, summary in fleet.items()
            for row in summary["date_candidate_cruises"]
            if row["master_track_doi_suffix"] is not None
        ]
        reviewed = list(pool.map(lambda task: batch(task, parents), planned))
    pairs = [entry for source in reviewed for entry in source["comparisons"]]
    return {
        "ordinary_exact_native_parent_count": 145,
        "regional_preselection_bounds_wsen": SEARCH_RECTANGLE,
        "ordinary_parent_footprints_intersecting_preselection": len(parents),
        "ordinary_parent_metadata_sha256": metadata,
        "fleet_registry": fleet,
        "cruises_queried_with_public_master_track": len(reviewed),
        "complete_actual_sample_tables_parsed": sum(source["position_table"]["complete_timestamped_table_parsed"] for source in reviewed),
        "actual_sample_position_records": sum(source["position_table"].get("position_records", 0) for source in reviewed),
        "product_track_pairs_with_comparable_position_records": len(pairs),
        "pairs_with_some_positions_in_footprint_at_any_track_time": sum(p["in_parent_footprint_any_track_day"] > 0 for p in pairs),
        "pairs_with_same_utc_day_and_footprint_positions": sum(p["in_parent_footprint_same_utc_day"] > 0 for p in pairs),
        "pairs_with_plus_minus_3min_and_footprint_positions": sum(p["in_parent_window_plus_minus_3min_and_parent_footprint"] > 0 for p in pairs),
        "pairs_with_exact_parent_time_and_footprint_positions": sum(p["in_exact_parent_time_and_footprint"] > 0 for p in pairs),
        "anonymous_body_bytes_read": sum(status["registry"]["body_bytes"] for status in fleet.values())
            + sum(source["position_table"]["body_bytes"] for source in reviewed),
        "track_table_evidence": reviewed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_catalogue_cache", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(query(args.ordinary_catalogue_cache), indent=2) + "\n", encoding="utf-8")
