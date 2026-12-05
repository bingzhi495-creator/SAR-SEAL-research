"""Join open Ocean Race onboard report times to ordinary native Sentinel-1 metadata."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import re
from statistics import median
from urllib.parse import quote

import requests
from shapely import make_valid
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import unary_union

BASE = "https://erddap.emodnet-physics.eu/erddap"
TRACK_ROUTE = "/tabledap/OCEANRACE.csv"
TRACK_FIELDS = "time,latitude,longitude,PLATFORMCODE,platformType_code,TIME_QC"
RF = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
CLOCK = re.compile(r"\d{8}T\d{6}")
CBB8 = "S1A_IW_RAW__0SDV_20230502T005955_20230502T010028_048348_05D091_CBB8"


def read_capped(path, limit, *, query=None, base=BASE):
    url = base + path
    if query:
        url += "?" + quote(query, safe=",=&")
    headers = {"Accept-Encoding": "identity", "User-Agent": "Civil Maritime Research Archive Check/1.0"}
    with requests.get(url, headers=headers, timeout=(8, 18), stream=True, auth=lambda request: request) as response:
        data = bytearray()
        for block in response.iter_content(8192):
            data.extend(block)
            if len(data) > limit:
                raise ValueError(f"Read exceeds configured cap for {path}")
        receipt = {"url": url, "http": response.status_code, "bytes": len(data),
                   "sha256": hashlib.sha256(data).hexdigest()}
    if receipt["http"] != 200:
        raise ValueError(receipt)
    return bytes(data), receipt


def metadata(identifier):
    raw, receipt = read_capped(f"/info/{identifier}/index.json", 40_000)
    rows = json.loads(raw)["table"]["rows"]
    global_fields = {
        name: value for _, var, name, _, value in rows
        if var == "NC_GLOBAL" and name in {"title", "time_coverage_start", "time_coverage_end", "license"}
    }
    return {"receipt": receipt, **global_fields}


def records(path, query, cap):
    payload, receipt = read_capped(path, cap, query=query)
    rows = list(csv.DictReader(StringIO(payload.decode("utf-8"))))
    if rows[0]["time"] != "UTC":
        raise ValueError("The feed no longer declares UTC")
    return rows[1:], receipt


def raw_catalogue(cache):
    entries = {}
    for path in sorted(cache.glob("cmr*.json")):
        entries.update(json.loads(path.read_text(encoding="utf-8-sig")))
    if len(entries) != 144:
        raise ValueError("Expected 144 CMR raw catalogue footprints")
    footprints = {
        name: unary_union([make_valid(Polygon(points)) for points in entry["points"]])
        for name, entry in entries.items()
    }
    alternate = json.loads((cache / "cdse_20250331T094256.json").read_text(encoding="utf-8-sig"))["value"][0]
    footprints[alternate["Name"].removesuffix(".SAFE")] = make_valid(shape(alternate["GeoFootprint"]))
    return footprints


def raw_interval(name):
    return tuple(datetime.strptime(t, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc) for t in CLOCK.findall(name)[:2])


def valid_sailboats(rows):
    valid = set()
    for row in rows:
        if row["platformType_code"] != "FB":
            raise ValueError("Unexpected platform returned by the FB query")
        try:
            clock = datetime.fromisoformat(row["time"].replace("Z", "+00:00"))
            longitude, latitude = float(row["longitude"]), float(row["latitude"])
        except ValueError:
            continue
        if (clock.utcoffset().total_seconds() == 0 and -180 <= longitude <= 180 and -90 <= latitude <= 90
                and row["PLATFORMCODE"] and row["TIME_QC"] == "1"):
            valid.add((clock, longitude, latitude, row["PLATFORMCODE"]))
    return valid


def raw_descriptor(cache, name):
    labels = json.loads((cache / "names.json").read_text(encoding="utf-8-sig"))
    identifier, = (item for item in labels if CLOCK.search(name)[0].lower() in item)
    raw, receipt = read_capped(identifier + "/burst_0/echo/zarr.json", 6000, base=RF)
    item = json.loads(raw)
    return {"receipt": receipt, "shape": item["shape"], "dtype": item["data_type"]}


def gap(clock, start, end):
    return max(0.0, (start - clock).total_seconds(), (clock - end).total_seconds())


def great_circle_km(lon_a, lat_a, lon_b, lat_b):
    x, y = math.radians(lon_b - lon_a), math.radians(lat_b - lat_a)
    a, b = math.radians(lat_a), math.radians(lat_b)
    v = math.sin(y / 2) ** 2 + math.cos(a) * math.cos(b) * math.sin(x / 2) ** 2
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1, max(0, v))))


def nearest_boundary_km(footprint, point):
    if footprint.covers(point):
        return 0.0
    polygons = list(footprint.geoms) if footprint.geom_type == "MultiPolygon" else [footprint]
    return min(great_circle_km(point.x, point.y, x, y)
               for polygon in polygons for x, y in polygon.segmentize(.02).exterior.coords)


def joined_result(by_day, footprints):
    output = []
    for name, footprint in sorted(footprints.items()):
        start, end = raw_interval(name)
        observations = by_day.get(start.date(), [])
        if not observations:
            continue
        scored = [(gap(t, start, end), Point(x, y), code) for t, x, y, code in observations]
        near = [(dt, position, code) for dt, position, code in scored if dt <= 180]
        in_window = [(dt, position, code) for dt, position, code in near if dt == 0]
        output.append({
            "raw_parent": name, "observations_same_day_global": len(observations),
            "raw_footprint_observations_same_day": sum(footprint.covers(p) for _, p, _ in scored),
            "minimum_time_gap_outside_raw_seconds": min(d for d, _, _ in scored),
            "global_within_margin_180_seconds": len(near), "global_inside_raw_clock_interval": len(in_window),
            "global_platforms_inside_raw_clock_interval": len({k for _, _, k in in_window}),
            "footprint_and_within_margin_180_seconds": sum(footprint.covers(p) for _, p, _ in near),
            "sampled_distance_range_km_inside_clock": [
                min(nearest_boundary_km(footprint, p) for _, p, _ in in_window),
                max(nearest_boundary_km(footprint, p) for _, p, _ in in_window),
            ] if in_window else [],
        })
    return output


def roster_2025(footprints):
    day_begin = datetime(2025, 8, 10, tzinfo=timezone.utc)
    day_end = datetime(2025, 9, 22, tzinfo=timezone.utc)
    coast_box = box(-15, 33, 22, 58)
    present = [(name, geo) for name, geo in footprints.items() if day_begin <= raw_interval(name)[0] < day_end]
    return {"ordinary_raw_parents_in_declared_dates": len(present),
            "raw_parents_intersecting_conservative_itinerary_region": sum(geo.intersects(coast_box) for _, geo in present)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=5) as executor:
        sources = {k: executor.submit(metadata, k) for k in ("OCEANRACE", "Volvo_OceanRace_17_18")}
        candidate = executor.submit(raw_descriptor, args.catalogue_cache, CBB8)
        data = executor.submit(records, TRACK_ROUTE, TRACK_FIELDS + '&platformType_code="FB"', 850_000)
        late = executor.submit(records, TRACK_ROUTE, TRACK_FIELDS + "&time>=2025-06-20T00:00:00Z&time<=2025-06-20T23:59:59Z", 25_000)
        rows, track_receipt = data.result()
        buoys, buoy_receipt = late.result()
        feed_catalogue = {k: source.result() for k, source in sources.items()}
        array_receipt = candidate.result()
    valid = valid_sailboats(rows)
    by_day = defaultdict(list)
    by_platform = defaultdict(set)
    for point in valid:
        by_day[point[0].date()].append(point)
        by_platform[point[3]].add(point[0])
    timing = []
    for clocks in by_platform.values():
        clocks = sorted(clocks)
        timing.extend((b-a).total_seconds() for a, b in zip(clocks, clocks[1:]))
    footprint = raw_catalogue(args.catalogue_cache)
    joined = joined_result(by_day, footprint)
    result = {
        "raw_parent_count": len(footprint),
        "oldest_raw_acquisition_utc": min(raw_interval(name)[0] for name in footprint).isoformat(),
        "newest_raw_acquisition_utc": max(raw_interval(name)[0] for name in footprint).isoformat(),
        "direct_feed_metadata": feed_catalogue, "track_receipt": track_receipt,
        "filtered_output_rows": len(rows), "valid_unique_positions": len(valid),
        "participating_anon_platform_count": len(by_platform), "observed_utc_days": len(by_day),
        "observation_clock_min_max_utc": [min(x[0] for x in valid).isoformat(), max(x[0] for x in valid).isoformat()],
        "output_time_qc_counts": dict(Counter(row["TIME_QC"] for row in rows)),
        "positions_on_hour_boundary": sum(point[0].minute == 0 and point[0].second == 0 for point in valid),
        "minimum_median_between_reports_of_same_platform_s": [min(timing), median(timing)],
        "same_day_products": joined,
        "same_day_products_with_any_in_footprint_point": sum(d["raw_footprint_observations_same_day"] > 0 for d in joined),
        "same_time_and_footprint_points": sum(d["footprint_and_within_margin_180_seconds"] for d in joined),
        "native_descriptor_for_exact_clock_candidate": array_receipt,
        "last_calendar_date_of_unfiltered_feed": {"receipt": buoy_receipt, "platform_types": dict(Counter(x["platformType_code"] for x in buoys))},
        "organizer_2025_dates_and_coarse_route_zone": roster_2025(footprint),
        "admitted_whole_water_truth_km2": 0,
    }
    args.receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

