"""Bounded checks of public multibeam catalogues and scientific ship navigation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from io import StringIO
import json
from pathlib import Path
import re

import requests
from shapely import make_valid
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import unary_union

SERVER = "https://gis.ngdc.noaa.gov/arcgis/rest/services"
MULTIBEAM = SERVER + "/multibeam_datasets/MapServer/2/query"
TRACKLINE = SERVER + "/web_mercator/trackline_combined_dynamic/MapServer/0/query"
EUROFLEETS = "https://erddap.emodnet-physics.eu/erddap/tabledap/EUROFLEETS_CRUISE_METADATA.csv"
PANGAEA = "https://doi.pangaea.de/10.1594/PANGAEA."
TRACKS = {"933671": "CAB1", "973865": "D3C7"}
INDEX_FIELDS = "SURVEY_ID,SURVEY_TYPE,START_YR,END_YR,LAT_TOP,LAT_BOTTOM,LON_LEFT,LON_RIGHT"
CLOCK = re.compile(r"\d{8}T\d{6}")


def read(url, cap, query=None):
    headers = {"Accept-Encoding": "identity", "User-Agent": "Civil Maritime Research Archive Check/1.0"}
    with requests.get(url, params=query, headers=headers, auth=lambda r: r,
                      stream=True, timeout=(7, 14)) as response:
        body = bytearray()
        for block in response.iter_content(8192):
            body.extend(block)
            if len(body) > cap:
                raise ValueError(f"Response exceeded read boundary at {url}")
        receipt = {"url": url, "query": query, "http": response.status_code, "bytes": len(body),
                   "sha256": hashlib.sha256(body).hexdigest()}
    if receipt["http"] != 200:
        raise ValueError(receipt)
    return bytes(body), receipt


def api(url, query, cap=130_000):
    body, proof = read(url, cap, query)
    raw = json.loads(body)
    if "error" in raw or raw.get("exceededTransferLimit"):
        raise ValueError(f"Unexpected ArcGIS response at {url}")
    return raw, proof


def load_footprints(cache):
    cmr = {}
    for path in sorted(cache.glob("cmr*.json")):
        cmr.update(json.loads(path.read_text(encoding="utf-8-sig")))
    if len(cmr) != 144:
        raise ValueError("Expected approved ordinary CMR input data")
    out = {name: unary_union([make_valid(Polygon(points)) for points in row["points"]])
           for name, row in cmr.items()}
    cdse = json.loads((cache / "cdse_20250331T094256.json").read_text(encoding="utf-8-sig"))["value"][0]
    out[cdse["Name"].removesuffix(".SAFE")] = make_valid(shape(cdse["GeoFootprint"]))
    return out


def full_interval(name):
    return [datetime.strptime(t, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for t in CLOCK.findall(name)[:2]]


def query_date_interval(start, end):
    return f"START_TIME <= TIMESTAMP '{end:%Y-%m-%d %H:%M:%S}' AND END_TIME >= TIMESTAMP '{start:%Y-%m-%d %H:%M:%S}'"


def float_box(geometry):
    return ",".join(f"{coordinate:.8f}" for coordinate in geometry.bounds)


def multibeam_count(start, end, footprint=None):
    query = {"f": "json", "where": query_date_interval(start, end), "returnCountOnly": "true"}
    if footprint is not None:
        query.update({"geometry": float_box(footprint), "geometryType": "esriGeometryEnvelope",
                      "spatialRel": "esriSpatialRelIntersects", "inSR": 4326})
    combined, proof = api(MULTIBEAM, query, cap=8000)
    return {"survey_index_count": combined["count"], "receipt": proof}


def multibeam_product(pair):
    name, ground = pair
    start, end = full_interval(name)
    expanded_start = start - timedelta(seconds=180)
    expanded_end = end + timedelta(seconds=180)
    day = expanded_start.replace(hour=0, minute=0, second=0)
    last = expanded_end.replace(hour=23, minute=59, second=59)
    return name, {
        "native_window": multibeam_count(start, end, ground),
        "entire_day_or_days_containing_expanded_window": multibeam_count(day, last, ground),
    }


def official_control(date):
    start = datetime.fromisoformat(date).replace(tzinfo=timezone.utc)
    day = multibeam_count(start, start + timedelta(hours=23, minutes=59, seconds=59))
    if day["survey_index_count"] == 0:
        raise ValueError("Expected nonempty global survey day control")
    return day


def survey_footprints(row):
    west, south, east, north = (row[key] for key in ("LON_LEFT", "LAT_BOTTOM", "LON_RIGHT", "LAT_TOP"))
    if any(value is None for value in (west, south, east, north)):
        return []
    if west <= east:
        return [box(west, south, east, north)]
    return [box(west, south, 180, north), box(-180, south, east, north)]


def trackline_era(footprints, coastal):
    query = {"f": "json", "where": "END_YR >= 2019 AND START_YR <= 2025", "outFields": INDEX_FIELDS,
             "returnGeometry": "false", "resultRecordCount": 450}
    data, receipt = api(TRACKLINE, query)
    features = [feature["attributes"] for feature in data["features"]]
    attrs = [(feature, survey_footprints(feature)) for feature in features]
    missing_bounds = [feature for feature, geometry in attrs if not geometry]
    missing_checks = []
    for feature in missing_bounds:
        query = {
            "f": "geojson", "where": f"SURVEY_ID = '{feature['SURVEY_ID']}'", "outFields": "SURVEY_ID",
            "returnGeometry": "true", "outSR": 4326, "maxAllowableOffset": 0.02,
        }
        data, missing_receipt = api(TRACKLINE, query)
        geometries = [make_valid(shape(f["geometry"])) for f in data["features"] if f.get("geometry")]
        missing_checks.append({
            "survey_id": feature["SURVEY_ID"], "geometry_records": len(geometries),
            "same_year_raw_geometry_hits": sum(
                any(line.intersects(geometry) for line in geometries)
                for name, geometry in footprints.items()
                if feature["START_YR"] <= full_interval(name)[0].year <= feature["END_YR"]
            ),
            "receipt": missing_receipt,
        })
    candidates = []
    for name, geometry in sorted(footprints.items()):
        year = full_interval(name)[0].year
        ids = sorted({row["SURVEY_ID"] for row, bounds in attrs if row["START_YR"] <= year <= row["END_YR"]
                      and any(candidate.intersects(geometry) for candidate in bounds)})
        if ids:
            candidates.append({"raw_parent": name, "in_coastal_roster": name in coastal, "candidate_public_survey_ids": ids})
    return {"receipt": receipt, "survey_rows": len(features), "missing_geographic_boxes": len(missing_checks),
            "missing_geometry_recheck": missing_checks, "same_year_and_box_candidates": candidates}


def pangaea_track(doi, raw_tail, footprints):
    body, receipt = read(PANGAEA + doi, 480_000, {"format": "textfile"})
    metadata, tab = body.decode("utf-8").split("*/", 1)
    rows = list(csv.DictReader(StringIO(tab.strip()), delimiter="\t"))
    name, = [key for key in footprints if key.endswith(raw_tail)]
    start, end = full_interval(name)
    geometry = footprints[name]
    selected = []
    for row in rows:
        when = datetime.fromisoformat(row["Date/Time"]).replace(tzinfo=timezone.utc)
        if when.date() == start.date():
            point = Point(float(row["Longitude"]), float(row["Latitude"]))
            selected.append((max(0, (start-when).total_seconds(), (when-end).total_seconds()), geometry.covers(point)))
    return doi, {
        "receipt": receipt, "advertises_cc_by_4_0": "CC-BY-4.0" in metadata,
        "complete_table_rows": len(rows), "raw_parent": name, "same_day_points": len(selected),
        "closest_time_gap_seconds": min(gap for gap, _ in selected),
        "within_180_seconds": sum(gap <= 180 for gap, _ in selected),
        "within_parent_entire_day": sum(spatial for _, spatial in selected),
        "within_parent_and_within_180_seconds": sum(gap <= 180 and spatial for gap, spatial in selected),
    }


def eurofleet(footprints):
    body, receipt = read(EUROFLEETS, 34_000)
    rows = list(csv.DictReader(StringIO(body.decode("utf-8"))))[1:]
    matching = parents_by_date(footprints)
    date_only = []
    for row in rows:
        try:
            start, end = (datetime.fromisoformat(row[field].replace("Z", "+00:00")).date()
                          for field in ("time", "date_end"))
        except ValueError:
            continue
        for day, labels in matching.items():
            if start <= day <= end:
                date_only.extend({"cruise": row["cruise_ID"], "raw_parent": parent} for parent in labels)
    moved_evidence = {
        "planned_public_table_start_end": [r["time"] for r in rows if r["cruise_ID"] == "ERODOTO"] +
                                          [r["date_end"] for r in rows if r["cruise_ID"] == "ERODOTO"],
        "producer_final_report": "https://www.eurofleets.eu/download/ERODOTO-Cruise-Report.pdf#page=23",
        "producer_data_management_note": "https://www.eurofleets.eu/api/files/file/D4.15_Synthesis-of-the-data-management-follow-up-reports-v1.1_RBINS.pdf?prefix=files#page=54",
        "actual_date_range_from_final_cruise_log": ["2023-07-01", "2023-07-11"],
        "did_not_cover_planned_2023_06_27_day": True,
    }
    return {"receipt": receipt, "cruise_rows": len(rows), "date_only_pairs": len(date_only),
            "erodoto_date_reconciliation": moved_evidence}


def parents_by_date(footprints):
    result = {}
    for name in footprints:
        start, _ = full_interval(name)
        result.setdefault(start.date(), []).append(name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path)
    parser.add_argument("prior_coastal_roster_receipt", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    footprints = load_footprints(args.catalogue_cache)
    coastal = json.loads(args.prior_coastal_roster_receipt.read_text(encoding="utf-8-sig"))["scenes"]
    if len(coastal) != 36 or not set(coastal) <= footprints.keys():
        raise ValueError("Unexpected public coastal screening roster")
    with ThreadPoolExecutor(max_workers=6) as executor:
        era = executor.submit(trackline_era, footprints, coastal)
        pangaea = [executor.submit(pangaea_track, doi, key, footprints) for doi, key in TRACKS.items()]
        euro = executor.submit(eurofleet, footprints)
        controls = [executor.submit(official_control, day) for day in ("2022-09-12", "2024-03-11")]
        screened = dict(executor.map(multibeam_product, [(name, footprints[name]) for name in sorted(coastal)]))
        result = {
            "raw_parent_count": len(footprints), "coastal_parent_count": len(coastal),
            "multibeam": screened, "global_multibeam_controls": [future.result() for future in controls],
            "multibeam_raw_windows_with_candidates": sum(r["native_window"]["survey_index_count"] > 0 for r in screened.values()),
            "multibeam_entire_day_windows_with_candidates": sum(r["entire_day_or_days_containing_expanded_window"]["survey_index_count"] > 0 for r in screened.values()),
            "global_mgd77_era_catalogue": era.result(),
            "pangaea_actual_positions": dict(lookup.result() for lookup in pangaea),
            "eurofleets_public_report_consistency": euro.result(),
            "verified_contemporaneous_vessel_positives": 0,
            "whole_water_reference_area_admitted_km2": 0,
        }
    args.receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

