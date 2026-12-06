"""Join NASA VIIRS archived night-band geometry to ordinary RFInject parent catalogues."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import runpy

import requests
from shapely import make_valid
from shapely.geometry import shape


CMR = "https://cmr.earthdata.nasa.gov/search/"
SOURCES = {
    "VNP03DNB": "C1344465347-LAADS",
    "VJ103DNB": "C2105087273-LAADS",
    "VJ203DNB": "C3478434506-LAADS",
}
LOW = "1990-09-01T00:00:00Z,1990-09-01T00:07:00Z"
LIMIT = 100_000
PAD = timedelta(seconds=180)
ENDPOINT = "granules.json"
BASE = Path(__file__).resolve().parents[1]


def lookup(endpoint, params):
    for step in range(3):
        try:
            with requests.get(
                CMR + endpoint,
                params=params,
                timeout=(6, 12),
                stream=True,
                auth=lambda req: req,
                headers={"Accept-Encoding": "identity"},
            ) as response:
                response.raise_for_status()
                body = response.raw.read(LIMIT + 1, decode_content=True)
                status = response.status_code
                hit_count = int(response.headers["CMR-Hits"])
            break
        except requests.RequestException:
            if step == 2:
                raise
    if len(body) > LIMIT:
        raise ValueError("CMR metadata exceeded request byte limit")
    return json.loads(body)["feed"]["entry"], {
        "status": status,
        "catalogue_hits": hit_count,
        "response_bytes": len(body),
    }


def utc(value):
    value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError("Unqualified CMR acquisition time")
    return value


def controls(short, concept, outlines):
    collections, proof = lookup("collections.json", {"short_name": short})
    matching, = [item for item in collections if item["id"] == concept]
    options = {"collection_concept_id": concept, "page_size": 1}
    candidates, inventory = lookup(ENDPOINT, {
        **options,
        "page_size": 12,
        "temporal": "2024-09-10T04:00:00Z,2024-09-10T09:00:00Z",
        "bounding_box": "-130,-40,-20,30",
    })
    valid_controls = [(item, outlines(item)) for item in candidates]
    source, geometry = next(
        (item, geom) for item, geom in valid_controls
        if not geom.is_empty and 0 < geom.bounds[2] - geom.bounds[0] < 65
        and -60 < geom.centroid.y < 60
    )
    # Requery the actual item by ID with its own four-dimensional predicate.
    # A narrow bbox inside a published geometry avoids the same result via a world-wide box.
    point = geometry.representative_point()
    bounds = f"{max(-180,point.x-.02)},{max(-90,point.y-.02)},{min(180,point.x+.02)},{min(90,point.y+.02)}"
    start, stop = utc(source["time_start"]), utc(source["time_end"])
    own_params = {**options, "concept_id": source["id"], "bounding_box": bounds, "temporal":
                  ",".join(t.isoformat() for t in (start, stop))}
    positive, pos = lookup(ENDPOINT, own_params)
    negative, neg = lookup(ENDPOINT, {**options, "bounding_box": bounds, "temporal": LOW})
    if [i["id"] for i in positive] != [source["id"]] or pos["catalogue_hits"] != 1 or negative or neg["catalogue_hits"]:
        raise ValueError(f"Incomplete spatial and temporal CMR controls for {short}")
    return utc(matching["time_start"]), {
        "concept_id": concept,
        "metadata_read": proof,
        "archive_discovery": inventory,
        "first_archive_date": matching["time_start"],
        "control_source": source["id"],
        "control_temporal": own_params["temporal"],
        "control_spatial": bounds,
        "positive_control": pos,
        "premission_negative_control": neg,
    }


def scan(source, concept, product, geometry, water, start, stop, outlines):
    opts = {
        "collection_concept_id": concept,
        "page_size": 15,
        "bounding_box": ",".join(map(str, geometry.bounds)),
        "temporal": ",".join(t.isoformat() for t in (start - PAD, stop + PAD)),
    }
    entries, receipt = lookup(ENDPOINT, opts)
    if receipt["catalogue_hits"] != len(entries):
        raise ValueError(f"Unprocessed CMR pagination for {product}")
    exact = []
    for item in entries:
        local = outlines(item)
        begin, end = [utc(item[f"time_{side}"]) for side in ("start", "end")]
        interval_match = begin <= stop + PAD and end >= start - PAD
        if not interval_match:
            raise ValueError("CMR returned an out-of-window granule")
        exact.append({
            "granule_id": item["id"],
            "title": item["title"],
            "start_utc": item["time_start"],
            "stop_utc": item["time_end"],
            "range_validity": "outline_missing" if local.is_empty else "catalogued",
            "raw_footprint_intersection": geometry.intersection(local).area > 0,
            "nominal_water_intersection": water.intersection(local).area > 0,
            "midpoint_seconds_from_raw_midpoint": (
                begin + (end - begin) / 2 - (start + (stop - start) / 2)
            ).total_seconds(),
        })
    return source, product, {**receipt, "matches": exact}


def run(cache):
    catalogue = runpy.run_path(str(BASE / "sarfish_holdout_honduras_reference/probe.py"))
    helpers = runpy.run_path(str(BASE / "non_sar_catalogue_coastal_screen/screen.py"))
    outlines = helpers["cmr_polygons"]
    registry = catalogue["registry"](cache)
    raw_ocean, = json.loads((cache / "ocean.json").read_bytes())["features"]
    water = make_valid(make_valid(shape(raw_ocean["geometry"])).simplify(.025, preserve_topology=True))
    target_names = json.loads((BASE / "rfinject_iss_hsi_catalogue_join/receipt.json").read_bytes())["sea_possible_parents"]
    if len(target_names) != 43 or not set(target_names) <= registry.keys():
        raise ValueError("Expected the earlier 43 nominal marine coastal parents")
    with ThreadPoolExecutor(max_workers=8) as pool:
        tests = {name: pool.submit(controls, name, key, outlines) for name, key in SOURCES.items()}
        limits = {name: test.result() for name, test in tests.items()}
        tasks = []
        skipped = {}
        for name in sorted(target_names):
            scene = registry[name]
            covered = scene.intersection(water)
            source_times = re.findall(r"\d{8}T\d{6}", name)
            start, stop = map(catalogue["utc"], source_times[:2])
            if covered.area <= 0:
                raise ValueError("Marine source support changed")
            for source, concept in SOURCES.items():
                if stop + PAD < limits[source][0]:
                    skipped.setdefault(source, []).append(name)
                    continue
                tasks.append((source, concept, name, scene, covered, start, stop, outlines))
        observed = list(pool.map(lambda args: scan(*args), tasks))
    per_sensor = {}
    for source, product, stats in observed:
        per_sensor.setdefault(source, {})[product] = stats
    summary = {}
    for name, records in per_sensor.items():
        all_matches = [match for stats in records.values() for match in stats["matches"]]
        summary[name] = {
            "successful_requests": len(records),
            "response_bytes": sum(stats["response_bytes"] for stats in records.values()),
            "catalogue_hits": len(all_matches),
            "footprint_hits": sum(m["raw_footprint_intersection"] for m in all_matches),
            "nominal_water_hits": sum(m["nominal_water_intersection"] for m in all_matches),
            "outside_time_range": len(skipped.get(name, [])),
        }
    return {
        "source_catalogue": CMR,
        "mother_scenes": len(target_names),
        "time_pad_each_endpoint_seconds": PAD.total_seconds(),
        "source_controls": {k: v[1] for k, v in limits.items()},
        "by_source": summary,
        "skipped": skipped,
        "records": per_sensor,
        "pixels_read": False,
        "added_formal_scoreable_area_km2": 0,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_catalogue_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = run(args.ordinary_catalogue_cache)
    args.output.write_bytes((json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf8"))
    print(json.dumps(receipt["by_source"], sort_keys=True))
