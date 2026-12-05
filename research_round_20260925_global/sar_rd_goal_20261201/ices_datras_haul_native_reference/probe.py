"""Screen public GMT fisheries survey deployment records against verified Sentinel-1 IW parents."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree

import requests
from shapely.geometry import LineString, Point, Polygon, shape


ICES = "https://datras.ices.dk/WebServices/DATRASWebService.asmx/"
BUCKET = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree"
QUARTERS = (
    ("NS-IBTS", 2019, 1), ("NSSS", 2019, 2), ("FR-CGFS", 2020, 4),
    ("SWC-IBTS", 2020, 4), ("NS-IBTS", 2021, 3), ("BITS", 2023, 2),
    ("BITS", 2023, 3), ("NS-IBTS", 2024, 1), ("NS-IBTS", 2024, 2),
    ("BITS", 2024, 2), ("SE-SOUND", 2024, 2), ("BITS", 2024, 4),
    ("NS-IBTS", 2025, 3), ("BITS", 2025, 3),
)
PRIORITY = {
    ("NS-IBTS", 2021, 3): "D14F",
    ("NS-IBTS", 2024, 2): "C1E0",
    ("BITS", 2024, 2): "C1E0",
    ("SE-SOUND", 2024, 2): "C1E0",
    ("BITS", 2024, 4): "44A7",
    ("NS-IBTS", 2025, 3): "5996",
    ("BITS", 2025, 3): "5996",
}
CLOCK_ALLOWANCE = timedelta(seconds=59)


def request(url, params, cap):
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url, params=params, stream=True, timeout=(10, 23)) as response:
            body = response.raw.read(cap + 1, decode_content=True)
            if not response.ok or len(body) > cap:
                raise RuntimeError(f"Bounded anonymous read failed for {url} with status {response.status_code}")
            receipt = {"query": response.url, "status": response.status_code, "bytes": len(body), "sha256": sha256(body).hexdigest()}
            return body, receipt, response.headers.copy()


def filename_identity(name):
    match = re.match(r"(S1[A-CD])_IW_RAW__0S(?:DV|DH|SV|SH)_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})_", name)
    if match is None:
        raise ValueError(f"Unexpected validated parent product name {name}")
    return tuple(value.lower() for value in match.groups())


def load_metadata(cache):
    parents = {}
    hashes = {}
    for path in sorted(cache.glob("cmr[0-9]*.json")):
        body = path.read_bytes()
        hashes[path.name] = sha256(body).hexdigest()
        for full, row in json.loads(body).items():
            parents[full] = Polygon(row["points"][0]).buffer(0)
    path = cache / "cdse_20250331T094256.json"
    body = path.read_bytes()
    hashes[path.name] = sha256(body).hexdigest()
    for row in json.loads(body)["value"]:
        parents[row["Name"].removesuffix(".SAFE")] = shape(row["GeoFootprint"])
    if len(parents) != 145:
        raise RuntimeError("Unexpected input inventory size")
    output = {}
    by_identity = {}
    for parent, polygon in parents.items():
        identity = filename_identity(parent)
        start, stop = [
            datetime.strptime(v.upper(), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            for v in identity[1:3]
        ]
        if polygon.is_empty or polygon.bounds[2] - polygon.bounds[0] > 180:
            raise ValueError("Antimeridian or unexpected geometry")
        output[parent] = (start, stop, polygon)
        by_identity[identity] = parent
    return output, by_identity, hashes


def live_inventory(known):
    body, receipt, headers = request(BUCKET, {"limit": 256, "recursive": "false"}, 120_000)
    if re.search(r'rel="next"', headers.get("Link", "")):
        raise ValueError("Public bucket root has another page")
    entries = json.loads(body)
    products = {}
    for record in entries:
        name = record["path"]
        match = re.fullmatch(r"(s1[a-cd])-iw-raw-s-([vh][vh])-(\d{8}t\d{6})-(\d{8}t\d{6})-(\d{6})-([0-9a-f]{6})\.zarr", name)
        if match is None or record["type"] != "directory":
            continue
        mission, _pol, start, stop, orbit, take = match.groups()
        key = mission, start, stop, orbit, take
        products.setdefault(key, []).append(name)
    return receipt | {
        "top_level_entries": len(entries),
        "iw_zarr_directories": sum(len(variants) for variants in products.values()),
        "unique_queryable_iw_orbit_take_times": len(products),
        "intersects_prior_verified_parent_identities": len(products.keys() & known.keys()),
        "public_inventory_keys_without_geometry_in_prior_cache": [
            products[key] for key in sorted(products.keys() - known.keys())
        ],
        "prior_keys_absent_in_current_bucket": [
            known[key] for key in sorted(known.keys() - products.keys())
        ],
        "new_data_wave_bytes_read": 0,
    }


def parse_haul(node):
    row = {child.tag.rsplit("}", 1)[-1]: child.text for child in node}
    try:
        if not re.fullmatch(r"\d{1,4}", row["TimeShot"] or ""):
            return None
        observed = (row["TimeShot"] or "").zfill(4)
        duration = int(row["HaulDur"])
        epoch = datetime(
            int(row["Year"]), int(row["Month"]), int(row["Day"]),
            int(observed[:2]), int(observed[2:]), tzinfo=timezone.utc,
        )
        opening = (float(row["ShootLong"]), float(row["ShootLat"]))
        closing = (float(row["HaulLong"]), float(row["HaulLat"]))
    except (KeyError, ValueError, TypeError):
        return None
    if duration < 0 or not all(
        math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90
        for lon, lat in (opening, closing)
    ):
        return None
    return epoch, epoch + timedelta(minutes=duration), Point(*opening), Point(*closing), LineString((opening, closing))


def match(source, start, stop, polygon):
    counts = {
        "same_utc_day_hauls": 0,
        "where_either_endpoint_in_nominal_polygon_all_dates": 0,
        "where_either_endpoint_in_nominal_polygon_same_utc_day": 0,
        "straight_endpoint_segment_intersects_polygon_all_dates": 0,
        "straight_endpoint_segment_intersects_polygon_same_utc_day": 0,
        "quarter_haul_intervals_overlapping_raw_regardless_of_geography": 0,
        "approximate_segment_geo_and_haul_interval_time_overlap": 0,
        "at_least_one_endpoint_geo_and_haul_interval_time_overlap": 0,
        "opening_endpoint_geo_and_start_minute_time_overlap": 0,
    }
    closest = None
    for begins, ends, opening, closing, path in source:
        same_day = begins.date() == start.date()
        opening_in = polygon.covers(opening)
        closing_in = polygon.covers(closing)
        endpoint_in = opening_in or closing_in
        path_intersects = endpoint_in or polygon.intersects(path)
        interval_gap = max(
            (begins - CLOCK_ALLOWANCE - stop).total_seconds(), (start - ends - CLOCK_ALLOWANCE).total_seconds(), 0
        )
        near = interval_gap == 0
        counts["same_utc_day_hauls"] += same_day
        counts["where_either_endpoint_in_nominal_polygon_all_dates"] += endpoint_in
        counts["where_either_endpoint_in_nominal_polygon_same_utc_day"] += same_day and endpoint_in
        counts["straight_endpoint_segment_intersects_polygon_all_dates"] += path_intersects
        counts["straight_endpoint_segment_intersects_polygon_same_utc_day"] += same_day and path_intersects
        counts["quarter_haul_intervals_overlapping_raw_regardless_of_geography"] += near
        counts["approximate_segment_geo_and_haul_interval_time_overlap"] += path_intersects and near
        counts["at_least_one_endpoint_geo_and_haul_interval_time_overlap"] += endpoint_in and near
        counts["opening_endpoint_geo_and_start_minute_time_overlap"] += (
            opening_in and begins - CLOCK_ALLOWANCE <= stop and begins + CLOCK_ALLOWANCE >= start
        )
        if path_intersects:
            closest = interval_gap if closest is None else min(closest, interval_gap)
    return counts | {"closest_interval_gap_seconds_for_intersecting_path": closest}


def survey(entry, parents):
    acronym, year, quarter = entry
    body, receipt, _ = request(ICES + "getHHdata", {"survey": acronym, "year": year, "quarter": quarter}, 1_250_000)
    root = ElementTree.fromstring(body)
    if root.tag.rsplit("}", 1)[-1] != "ArrayOfCls_DatrasExchange_HH":
        raise ValueError("Unexpected DATRAS haul schema")
    valid = [row for node in root if (row := parse_haul(node)) is not None]
    search_results = []
    for parent, scene in parents.items():
        # Keep exact same-day cases even outside the polygon as temporal positive controls.
        counts = match(valid, *scene)
        if (
            parent.endswith("_" + PRIORITY.get(entry, "-"))
            or counts["approximate_segment_geo_and_haul_interval_time_overlap"]
            or counts["where_either_endpoint_in_nominal_polygon_same_utc_day"]
        ):
            search_results.append({"parent": parent} | counts)
    survey_days = sorted({record[0].date().isoformat() for record in valid})
    return {
        "survey": acronym, "year": year, "quarter": quarter, "response": receipt,
        "total_returned_rows": len(root), "rows_with_valid_minute_duration_and_endpoints": len(valid),
        "first_survey_utc_day": survey_days[0] if survey_days else None,
        "last_survey_utc_day": survey_days[-1] if survey_days else None,
        "priority_and_positive_join_results": search_results,
    }


def query(cache):
    parents, known, hashes = load_metadata(cache)
    with ThreadPoolExecutor(max_workers=6) as pool:
        public_tree = pool.submit(live_inventory, known)
        batches = list(pool.map(lambda task: survey(task, parents), QUARTERS))
        inventory = public_tree.result()
    rows = [pair for batch in batches for pair in batch["priority_and_positive_join_results"]]
    return {
        "ordinary_native_parent_count": len(parents),
        "ordinary_metadata_input_sha256": hashes,
        "clock_allowance_seconds_each_side": CLOCK_ALLOWANCE.total_seconds(),
        "current_open_bucket_inventory": inventory,
        "haul_endpoint_or_segment_provisional_overlap_count": sum(
            row["approximate_segment_geo_and_haul_interval_time_overlap"] for row in rows
        ),
        "launch_coordinate_and_minute_provisional_overlap_count": sum(
            row["opening_endpoint_geo_and_start_minute_time_overlap"] for row in rows
        ),
        "whole_water_vessel_truth_admitted_scenes": 0,
        "ordinary_http_decoded_bytes": inventory["bytes"] + sum(batch["response"]["bytes"] for batch in batches),
        "targeted_survey_quarters": batches,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(query(args.catalogue_cache), indent=2) + "\n", encoding="utf-8")
