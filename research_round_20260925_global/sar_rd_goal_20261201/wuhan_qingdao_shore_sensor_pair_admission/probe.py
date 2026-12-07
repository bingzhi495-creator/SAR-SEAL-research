"""Audit public Yangtze and Qingdao shore sensor releases against the known native IW archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re

import requests
from shapely.geometry import Point, Polygon, shape


FV_COMMIT = "f0456f5e8eba2298f3903d86a4942f34d9d5ea0f"
WHUT_COMMIT = "ac1a403ee37b15a0152110d0d495261089e4cae5"
NF_COMMIT = "7f68924a1056e1026522bac03d8cf5263f17cb34"
GITHUB = "https://api.github.com/repos/"
RAW = "https://raw.githubusercontent.com/"
FV = RAW + "MAPGroup/FVessel/" + FV_COMMIT + "/"
NF = RAW + "YuYin8/NFVessel_Datasets/" + NF_COMMIT + "/README.md"
WHUT = RAW + "yixiiii/Multi-Source-Fusion-for-Vessels/" + WHUT_COMMIT + "/README.md"
OSM = "https://api.openstreetmap.org/api/0.6/node/5329362105.json"
FV_PARTS = ("detection", "tracking", "fusion")


def read(url, cap):
    with requests.get(url, stream=True, auth=lambda req: req, timeout=(8, 17),
                      headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        data = response.raw.read(cap + 1, decode_content=True)
        receipt = {"url": url, "status": response.status_code, "bytes": len(data),
                   "sha256": sha256(data).hexdigest()}
    if len(data) > cap:
        raise ValueError("Public source exceeded the planned transfer cap")
    return data, receipt


def clock(value):
    return datetime.strptime(value, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def catalogue(cache):
    products = {name: Polygon(max(item["points"], key=len))
                for file in sorted(cache.glob("cmr[0-9]*.json"))
                for name, item in json.loads(file.read_bytes()).items()}
    record, = [entry for entry in json.loads((cache / "cdse_20250331T094256.json").read_bytes())["value"]
               if entry["Name"].endswith("_C426.SAFE")]
    products[record["Name"].removesuffix(".SAFE")] = shape(record["GeoFootprint"])
    if len(products) != 145 or any(not poly.is_valid for poly in products.values()):
        raise ValueError("Expected the 145 ordinary previously readable IW native mothers")
    return {name: (clock(name.split("_")[5]), clock(name.split("_")[6]), poly) for name, poly in products.items()}


def labelled_group(payload):
    rows = [(int(row[0]), row[1], tuple(map(int, row[2:6])))
            for row in csv.reader(StringIO(payload.decode("utf-8")))]
    if any(len(box) != 4 or min(box[2:]) < 1 for _, _, box in rows):
        raise ValueError("Invalid public label width or height")
    seconds = set(t for t, _, _ in rows)
    return rows, {"rows": len(rows), "distinct_relative_seconds": len(seconds),
                  "relative_seconds": [min(seconds), max(seconds)],
                  "distinct_label_keys": len({key for _, key, _ in rows})}


def geography(raw, coordinates):
    point = Point(coordinates)
    distances = {name: geometry.distance(point) for name, (_, _, geometry) in raw.items()}
    closest = min(distances, key=distances.get)
    return {"radar_nominal_polygons_covering_anchor": sum(distance == 0 for distance in distances.values()),
            "radar_nominal_polygons_within_one_planar_degree": sum(distance <= 1 for distance in distances.values()),
            "nearest_nominal_edge_planar_degrees": distances[closest],
            "nearest_nominal_raw_product": closest}


def compare_dates(raw, start, end):
    inside = [name for name, (a, b, _) in raw.items() if a <= end and b >= start]
    same_day = [name for name, (a, b, _) in raw.items() if a.date() <= end.date() and b.date() >= start.date()]
    return {"native_mothers_touching_date_window": len(same_day),
            "native_mothers_overlapping_time_window": len(inside),
            "minimum_interval_gap_seconds_globally": min(max((a - end).total_seconds(), (start - b).total_seconds(), 0)
                                                         for a, b, _ in raw.values())}


def compare(cache, output):
    urls = {"fv_readme": (FV + "README.md", 22_000), "nf_readme": (NF, 23_000),
            "whut_readme": (WHUT, 12_000), "qingdao_anchor": (OSM, 8_000),
            "whut_tree": (GITHUB + "yixiiii/Multi-Source-Fusion-for-Vessels/git/trees/" + WHUT_COMMIT + "?recursive=1", 15_000)}
    urls.update({kind: (FV + f"02_demo_metric/sample/Video-01_gt_{kind}.txt", 75_000) for kind in FV_PARTS})
    with ThreadPoolExecutor(max_workers=5) as pool:
        payloads = dict(zip(urls, pool.map(lambda item: read(*item), urls.values())))
    fv_doc = payloads["fv_readme"][0].decode()
    example_lon, example_lat = map(float, re.search(r"(?m)^\s*(114\.\d+)\|(30\.\d+)\|7\|-1\|20\|", fv_doc).groups())
    example_name = re.search(r"2022_05_10_(19_21_05)_(19_31_10)_b\.mp4", fv_doc)
    local = timezone(timedelta(hours=8))
    example_start, example_stop = (datetime.strptime("2022-05-10 " + value, "%Y-%m-%d %H_%M_%S")
                                   .replace(tzinfo=local).astimezone(timezone.utc) for value in example_name.groups())
    clock_samples = [datetime.fromtimestamp(int(value) / 1000, timezone.utc)
                     for value in re.findall(r"\b(165218\d{7})\b", fv_doc)]
    if not clock_samples or min(abs((value - example_start).total_seconds()) for value in clock_samples) > 15:
        raise ValueError("The publisher's representative camera clock did not agree with the AIS example epochs")
    labels, aggregates = {}, {}
    for kind in FV_PARTS:
        labels[kind], aggregates[kind] = labelled_group(payloads[kind][0])
    optical = {(second, box) for second, _, box in labels["tracking"]}
    fusion = {(second, box) for second, _, box in labels["fusion"]}
    label_in_fusion = {key for second, key, box in labels["tracking"] if (second, box) in fusion}
    if not fusion <= optical or optical != {(second, box) for second, _, box in labels["detection"]}:
        raise ValueError("Published independent optical and associated sample rows are no longer comparable")
    whut_readme = payloads["whut_readme"][0].decode()
    whut_lon, whut_lat = map(float, re.search(r"\[(114\.\d+), (30\.\d+)\]", whut_readme).groups())
    tree = json.loads(payloads["whut_tree"][0])
    if tree["sha"] != WHUT_COMMIT or tree["truncated"]:
        raise ValueError("Unexpected WHUT repository tree")
    qingdao, = json.loads(payloads["qingdao_anchor"][0])["elements"]
    nf_doc = payloads["nf_readme"][0].decode()
    if "29 March 2026 – 1 April 2026" not in nf_doc or "Qingren Dam" not in nf_doc:
        raise ValueError("NFVessel main capture campaign metadata changed")
    raw = catalogue(cache)
    qingdao_from = datetime(2026, 3, 29, tzinfo=local).astimezone(timezone.utc)
    qingdao_to = datetime(2026, 4, 2, tzinfo=local).astimezone(timezone.utc)
    by_source = {"native_mothers": len(raw),
                 "fvessel": {"clock_documentation_example_start_utc": example_start.isoformat(),
                              "clock_documentation_example_stop_utc": example_stop.isoformat(),
                              "public_example_ais_epoch_count": len(clock_samples),
                              "documented_example_comparison": compare_dates(raw, example_start, example_stop),
                              "documented_example_camera_location": geography(raw, (example_lon, example_lat)),
                              "anonymous_actual_relative_label_sample": aggregates,
                              "same_second_identical_optical_box_rows_without_fusion_assignment": len(optical - fusion),
                              "entire_optical_tracks_with_no_same_second_fusion_label": aggregates["tracking"]["distinct_label_keys"] - len(label_in_fusion),
                              "full_collection_acquisition_time_not_verified": True},
                 "whut": {"public_tree_files": [entry["path"] for entry in tree["tree"] if entry["type"] == "blob"],
                          "documented_station_location": geography(raw, (whut_lon, whut_lat)),
                          "absolute_frame_times_verified": False},
                 "nfvessel": {"main_local_capture_date_first": "2026-03-29", "main_local_capture_date_last": "2026-04-01",
                              "public_location_unsurveyed_proxy": geography(raw, (qingdao["lon"], qingdao["lat"])),
                              "published_main_campaign_comparison": compare_dates(raw, qingdao_from, qingdao_to),
                              "authors_claim_main_label_instances": 19035,
                              "authors_claim_main_frames": 10326, "main_binary_labels_not_fetched": True},
                 "sources": {name: pair[1] for name, pair in payloads.items()},
                 "public_bytes": sum(pair[1]["bytes"] for pair in payloads.values()),
                 "new_formally_admitted_water_km2": 0, "new_verified_same_passage_ships": 0}
    output.write_text(json.dumps(by_source, sort_keys=True, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in by_source.items() if k != "sources"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare(args.cache, args.out)
