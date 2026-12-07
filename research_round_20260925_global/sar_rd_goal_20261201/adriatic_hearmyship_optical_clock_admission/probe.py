"""Read the public Croatian shore-observation event clocks and compare RFInject geometry."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

import requests
from shapely.geometry import Point, Polygon, shape


EVENTS = "https://hearmyship.fer.hr/api/vessels-download?"
DATACITE = "https://api.datacite.org/dois/10.57760/sciencedb.13099"
SPLIT = "https://labs.pfst.hr/maritime-dataset/"
SIBENIK_POINT = (15.879271, 43.728400)
SPLIT_POINT = (16 + 25 / 60 + 48 / 3600, 43 + 30 / 60 + 4 / 3600)


def read(url, cap):
    with requests.get(url, stream=True, auth=lambda req: req, timeout=(8, 18),
                      headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        data = response.raw.read(cap + 1, decode_content=True)
        record = {"source": url, "http_status": response.status_code, "bytes": len(data),
                  "sha256": sha256(data).hexdigest()}
    if len(data) > cap:
        raise ValueError("Source exceeded the bounded metadata read limit")
    return data, record


def clock(text):
    return datetime.strptime(text, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def native_catalogue(cache):
    products = {key: Polygon(max(value["points"], key=len)) for file in sorted(cache.glob("cmr[0-9]*.json"))
                for key, value in json.loads(file.read_bytes()).items()}
    item, = [record for record in json.loads((cache / "cdse_20250331T094256.json").read_bytes())["value"]
             if record["Name"].endswith("_C426.SAFE")]
    products[item["Name"].removesuffix(".SAFE")] = shape(item["GeoFootprint"])
    if len(products) != 145 or any(not geometry.is_valid for geometry in products.values()):
        raise ValueError("Expected the already-read verified catalogue of 145 independent RAW mothers")
    return {name: (clock(name.split("_")[5]), clock(name.split("_")[6]), geometry)
            for name, geometry in products.items()}


def geography(point, raw):
    p = Point(point)
    extent = {k: info[2].distance(p) for k, info in raw.items()}
    nearest = min(extent, key=extent.get)
    return {"containing_nominal_mother_footprints": sum(value == 0 for value in extent.values()),
            "mothers_within_one_degree_of_station": sum(value <= 1 for value in extent.values()),
            "nearest_by_planar_degree_product": nearest,
            "neighbor_min_planar_distance_degrees": extent[nearest]}


def study(cache, output):
    with ThreadPoolExecutor(max_workers=3) as thread:
        events_read = thread.submit(read, EVENTS, 1_300_000)
        doi_read = thread.submit(read, DATACITE, 40_000)
        split_read = thread.submit(read, SPLIT, 35_000)
        events_body, events_transfer = events_read.result()
        doi_body, doi_transfer = doi_read.result()
        split_body, split_transfer = split_read.result()
    events = json.loads(events_body)
    times = [datetime.fromisoformat(event["time"].replace("Z", "+00:00")) for event in events]
    if not events or any(time.utcoffset().total_seconds() != 0 for time in times):
        raise ValueError("All public events should have parseable UTC timestamps")
    unique_dates = {time.date() for time in times}
    raw = native_catalogue(cache)
    same_day_raw = [name for name, (lo, hi, _) in raw.items() if lo.date() in unique_dates or hi.date() in unique_dates]
    within_record_span = [name for name, (lo, hi, _) in raw.items() if lo <= max(times) and hi >= min(times)]
    nearest_seconds = min(max((lo - t).total_seconds(), (t - hi).total_seconds(), 0)
                          for t in times for lo, hi, _ in raw.values())
    temporal_180 = [(name, t) for name, (lo, hi, _) in raw.items() for t in times
                    if max((lo - t).total_seconds(), (t - hi).total_seconds(), 0) <= 180]
    gis = geography(SIBENIK_POINT, raw)
    gis["joint_180_seconds_and_station_footprint_pairs"] = sum(raw[name][2].covers(Point(SIBENIK_POINT))
                                                               for name, _ in temporal_180)
    rights = json.loads(doi_body)["data"]["attributes"]["rightsList"]
    result = {"native_mothers": len(raw),
              "hearmyship": {"public_api": events_transfer, "doi_metadata": doi_transfer,
                             "licence_spdx": [item["rightsIdentifier"] for item in rights],
                             "rows": len(events), "unique_event_times": len(set(times)),
                             "first_event_utc": min(times).isoformat(), "last_event_utc": max(times).isoformat(),
                             "days_with_events": len(unique_dates),
                             "rows_with_numeric_coordinates": sum(type(e.get("latitude")) in (int, float)
                                                                  and type(e.get("longitude")) in (int,float)
                                                                  for e in events),
                             "no_geospatial_event_labels_extracted": True,
                             "raw_mothers_within_full_record_span": len(within_record_span),
                             "raw_mothers_on_recorded_event_days": len(same_day_raw),
                             "raw_event_pairs_within_180s_globally": len(temporal_180),
                             "minimum_event_to_raw_interval_seconds_globally": nearest_seconds,
                             "known_channel_crossing": gis},
              "split_port": {"publisher": split_transfer,
                             "archive_link_available_on_publisher_page": bool(re.search(rb'href=["\']data\.zip["\']', split_body)),
                             "known_station": geography(SPLIT_POINT, raw)},
              "total_read_bytes": events_transfer["bytes"] + doi_transfer["bytes"] + split_transfer["bytes"],
              "new_formally_admitted_water_km2": 0, "new_verified_contemporaneous_vessels": 0}
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    study(args.cache, args.out)
