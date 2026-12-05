"""Check the open OAM STAC catalogue for near-time optical coverage of coastal RAW."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import requests
import shapely
from shapely.geometry import Polygon, shape

API = "https://api.imagery.hotosm.org/stac/search"
LIMIT = 16
MAX_BODY = 32_000
PAD = timedelta(minutes=3)


def parse_time(value):
    return datetime.strptime(value, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def stac_time(value):
    return value.isoformat().replace("+00:00", "Z")


def search(params):
    for attempt in range(2):
        try:
            with requests.get(API, params=params, timeout=(7, 15), stream=True,
                              headers={"Accept-Encoding": "identity"},
                              auth=lambda request: request) as response:
                response.raise_for_status()
                payload = response.raw.read(MAX_BODY + 1)
            break
        except (requests.Timeout, requests.ConnectionError):
            if attempt:
                raise
    if len(payload) > MAX_BODY:
        raise ValueError("STAC metadata exceeded the registered per-request cap")
    data = json.loads(payload)
    if data.get("type") != "FeatureCollection":
        raise ValueError("Expected a STAC Features result")
    items = data["features"]
    remainder = any(link["rel"] == "next" for link in data["links"])
    return items, {
        "url": (response.history[0] if response.history else response).request.url,
        "status": response.status_code,
        "bytes_read": len(payload),
        "sha256": sha256(payload).hexdigest(),
        "result_count": len(items),
        "next_page_present": remainder,
    }


def selected_parents(cache, coastal_index):
    known = json.loads(coastal_index.read_text(encoding="utf-8"))["scenes"]
    parents = {}
    for idx in range(15):
        ordinary = json.loads((cache / f"cmr{idx}.json").read_bytes())
        parents.update({key: Polygon(max(row["points"], key=len)) for key, row in ordinary.items() if key in known})
    cdse = json.loads((cache / "cdse_20250331T094256.json").read_bytes())["value"]
    row, = cdse
    parents[row["Name"].removesuffix(".SAFE")] = shape(row["GeoFootprint"])
    if set(parents) != set(known):
        raise ValueError("Parent snapshot does not match the documented coastal selection")
    return parents


def evaluate(geometry, items, start, end):
    checked = []
    for item in items:
        props = item["properties"]
        if item.get("geometry") is None:
            continue
        f = geometry.intersection(shapely.make_valid(shape(item["geometry"])))
        if f.area <= 0:
            continue
        gsd = props.get("gsd")
        utc = props.get("datetime")
        offset = None
        if utc:
            tm = datetime.fromisoformat(utc.replace("Z", "+00:00"))
            offset = round(max((start - tm).total_seconds(), (tm - end).total_seconds(), 0), 3)
        checked.append({
            "item_id": item["id"],
            "nominal_overlap_km2": round(f.area * 12364 * math.cos(math.radians(f.centroid.y)), 6),
            "nominal_object_datetime": utc,
            "start_datetime": props.get("start_datetime"),
            "end_datetime": props.get("end_datetime"),
            "offset_from_parent_interval_seconds": offset,
            "platform_type": props.get("oam:platform_type"),
            "gsd_m": gsd,
            "footprint_source": props.get("oam:footprint_source"),
            "estimated_time_flag": props.get("oam:acquisition_time_estimated"),
            "acquisition_clock_description": props.get("oam:acquisition_source"),
        })
    return checked


def check_case(scene):
    name, poly = scene
    start, end = [parse_time(value) for value in name.split("_")[5:7]]
    date_begin = start.replace(hour=0, minute=0, second=0)
    date_end = date_begin + timedelta(days=1, microseconds=-1)
    result = {}
    params = {"collections": "openaerialmap", "bbox": ",".join(map(str, poly.bounds)), "limit": LIMIT}
    for label, left, right in (
        ("overpass_plus_minus_180s", start - PAD, end + PAD),
        ("utc_date", date_begin, date_end),
    ):
        try:
            items, receipt = search({**params, "datetime": f"{stac_time(left)}/{stac_time(right)}"})
            result[label] = {
                **receipt,
                "positive_geometric_overlaps": evaluate(poly, items, start, end),
            }
        except (requests.RequestException, ValueError) as exc:
            result[label] = {"error": type(exc).__name__}
    return name, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public_cmr_cache", type=Path)
    parser.add_argument("previous_public_coastal_inventory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    params = {"collections": "openaerialmap", "limit": 1,
              "datetime": "2022-01-01T00:00:00Z/2022-12-31T23:59:59Z"}
    items, control = search(params)
    point, = items
    control["sample_item_time_fields"] = {key: point["properties"].get(key)
                                         for key in ("datetime", "start_datetime", "end_datetime")}
    control["sample_pixel_size_m"] = point["properties"].get("gsd")
    control["sample_footprint_source"] = point["properties"].get("oam:footprint_source")
    parents = selected_parents(args.public_cmr_cache, args.previous_public_coastal_inventory)
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = dict(pool.map(check_case, sorted(parents.items())))
    result = {
        "source": API,
        "positive_control": control,
        "parent_count": len(results),
        "coastal_selection": "previous public >=800km2 approximate nominal ocean exposure",
        "parents": results,
        "optical_pixel_data_downloaded": False,
        "IQ_samples_downloaded": False,
        "independently_scoring_ship_points": 0,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
