"""Check upstream scene membership and object transfer without evaluating detector predictions."""

import argparse
import csv
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import requests
import zstandard
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

OPENSAR = "https://huggingface.co/datasets/opensar-insight/vessel-detection-dataset/resolve/e90a0c0465cfb8484b4f356ef968d976054f453a"
SARFISH = "https://raw.githubusercontent.com/DIUx-xView/SARFish/bfef9694946d192ce7f66c5c5f97d5be364de02c/reference/labels/xView3_SLC_GRD_correspondences.csv"
UPSTREAM = "https://raw.githubusercontent.com/ESA-PhiLab/OpenSARInsight/192ded687391b536180af29d59c07ace9cb0344f/backend/dataset_generation_scripts/DVD_dataset_generation/SLCvalidation.csv"
SOURCES = {
    "mapping.csv": (SARFISH, "e753182c05bac2793a0db59d6fa66a42fcf5a95dd8bb607e30b06f0dc2ab2c64"),
    "SLCvalidation.csv": (UPSTREAM, "ad4b99a7a08a6d09e9dff3a7b0be26e2f315975ccaadfcc11607ea502ab0cf08"),
    "Tanner_SLC_validation.csv": ("https://raw.githubusercontent.com/John-J-Tanner/Extract-SARFish-Data/9a06750051ab61ff0f8f86cf4317788295c8a909/Labels/SLC_validation.csv", "ad4b99a7a08a6d09e9dff3a7b0be26e2f315975ccaadfcc11607ea502ab0cf08"),
    "train_labels.tar.zst": (OPENSAR + "/train/train_labels.tar.zst", "eacce986c1c63e5ee508bae84c7d8c743f49a8bab32f8ef9046c802d685ec91b"),
    "val_labels.tar.zst": (OPENSAR + "/val/val_labels.tar.zst", "5abe968a54ad6fc863ab39ef7e7acfa1e2a11cfb9563e9f02d616a15ec64b3fe"),
    "test_labels.tar.zst": (OPENSAR + "/test/test_labels.tar.zst", "649af181e149733f6ddbdea457a50c6ea7fbce6a979797e2557276a68045e4dc"),
}


def fetch_verified(local_dir, name):
    path = local_dir / name
    url, checksum = SOURCES[name]
    if not path.is_file():
        response = requests.get(url, timeout=(10, 60))
        response.raise_for_status()
        data = response.content
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("Unexpected download for " + name)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("Source identity check failed: " + name)
    return data


def parse_csv(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def parse_patches(data):
    records = defaultdict(list)
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as raw:
        with tarfile.open(fileobj=raw, mode="r|") as archive:
            for member in archive:
                if member.isfile() and member.name.endswith(".xml"):
                    record = ET.fromstring(archive.extractfile(member).read())
                    records[record.findtext("SARData/SARProduct")].append(record)
    return records


def key(lat, lon):
    return (round(float(lat), 7), round(float(lon), 7))


def audit(patches, truth_rows):
    by_swath_geo = defaultdict(list)
    for row in truth_rows:
        k = (row["swath_index"], key(row["detect_lat"], row["detect_lon"]))
        by_swath_geo[k].append(row)
    source_points = defaultdict(list)
    for row in truth_rows:
        source_points[row["swath_index"]].append((float(row["detect_lon"]),float(row["detect_lat"]),row["detect_id"]))
    chip_missing=0
    chip_extra=0
    chips_with_differences=0
    polygons = defaultdict(list)
    offsets = defaultdict(Counter)
    expected_native_bounds = defaultdict(list)
    recorded, observed_native_ids = set(), set()
    n_xml, n_unique_matches, conflicts, inside_hits = 0, 0, Counter(), 0
    for patch in patches:
        swath = patch.findtext("SARData/SLCSwath")
        c = patch.find("ProcessingData/Corner_Coord")
        poly = Polygon(list(zip(map(float, c.findtext("Longitude").split()), map(float, c.findtext("Latitude").split()))))
        if not poly.is_valid:
            raise ValueError("Invalid polygon")
        polygons[swath].append(poly)
        x0,y0,x1,y1=poly.bounds
        chip_expected={rid for x,y,rid in source_points[swath] if x0<=x<=x1 and y0<=y<=y1 and poly.covers(Point(x,y))}
        chip_linked=set()
        cols = list(map(float, c.findtext("SARData_Sample").split()))
        lines = list(map(float, c.findtext("SARData_Line").split()))
        expected_native_bounds[swath].append((min(cols),max(cols),min(lines),max(lines)))
        for obj in patch.findall(".//List_of_ships/Ship"):
            n_xml += 1
            cent = obj.find("Centroid_Position")
            rows = by_swath_geo.get((swath,key(cent.findtext("Latitude"),cent.findtext("Longitude"))),[])
            if len(rows) != 1:
                conflicts["geo_match_ambiguous_or_missing"] += 1
                continue
            row = rows[0]
            n_unique_matches += 1
            recorded.add(row["detect_id"])
            chip_linked.add(row["detect_id"])
            observed_native_ids.add((swath,row["detect_id"]))
            x = float(row["detect_scene_column"])
            y = float(row["detect_scene_row"])
            delta = (round(x-float(cent.findtext("SARData_Sample")),6),round(y-float(cent.findtext("SARData_Line")),6))
            offsets[swath][delta] += 1
            if obj.findtext("Is_Vessel","").lower() != row["is_vessel"].lower():
                conflicts["class_source_" + (row["is_vessel"] or "unknown") + "_xml_" + obj.findtext("Is_Vessel","missing")] += 1
            if obj.findtext("Confidence","").upper() != row["confidence"].upper():
                conflicts["confidence_disagrees"] += 1
            inside_hits += poly.covers(Point(float(row["detect_lon"]),float(row["detect_lat"])))
        chip_missing += len(chip_expected-chip_linked)
        chip_extra += len(chip_linked-chip_expected)
        chips_with_differences += chip_linked != chip_expected
    unions = {swath:unary_union(items) for swath,items in polygons.items()}
    geo_in = {r["detect_id"] for r in truth_rows if r["swath_index"] in unions and unions[r["swath_index"]].covers(Point(float(r["detect_lon"]),float(r["detect_lat"])))}
    row_by_id = {r["detect_id"]:r for r in truth_rows}
    def class_counts(ids):
        return dict(sorted(Counter((row_by_id[i]["confidence"] or "unspecified") + "/" + (row_by_id[i]["is_vessel"] or "unspecified") for i in ids).items()))
    # Only one constant is admitted per full swath. Swaths without anchors remain unknown.
    eligible_swaths = [s for s in expected_native_bounds if len(offsets[s])==1]
    native_ids=set()
    for swath in eligible_swaths:
        dx,dy = next(iter(offsets[swath]))
        bounds=np.asarray(expected_native_bounds[swath])
        for r in truth_rows:
            if swath != r["swath_index"]:
                continue
            x=float(r["detect_scene_column"])-dx
            y=float(r["detect_scene_row"])-dy
            if ((bounds[:,0]<=x)&(x<=bounds[:,1])&(bounds[:,2]<=y)&(y<=bounds[:,3])).any():
                native_ids.add((swath,r["detect_id"]))
    subset_recorded={p for p in observed_native_ids if p[0] in eligible_swaths}
    return {
        "patches":len(patches), "all_reference_unique_ids_full_original_scene":len(row_by_id),
        "upstream_source_types_among_matched":dict(Counter(row_by_id[i]["source"] for i in recorded)),
        "published_xml_object_rows":n_xml,"unique_geo_join_rows_at_7_decimals":n_unique_matches,
        "distinct_linked_ids":len(recorded),"xml_object_centers_inside_own_corner_polygon":inside_hits,
        "field_or_join_conflicts":dict(conflicts),
        "distinct_ids_inside_same_swath_geographic_union":len(geo_in),
        "per_chip_source_extra_missing_check":{"missing_source_objects_from_xml":chip_missing, "extra_xml_objects_outside_chip":chip_extra,"chips_with_differences":chips_with_differences},
        "inside_geo_union_missing_xml":class_counts(geo_in-recorded),
        "present_in_xml_outside_geo_union":class_counts(recorded-geo_in),
        "native_reference_minus_xml_col_row_mode_by_swath":{
            s: {"count":sum(v.values()),"distinct_offsets":len(v), "most_common_offset_and_count":v.most_common(4)}
            for s,v in sorted(offsets.items())},
        "native_exact_constant_offset_swaths":eligible_swaths,
        "native_constant_offset_subset_upstream_objects":len(native_ids),
        "native_constant_offset_subset_xml_objects":len(subset_recorded),
        "native_constant_offset_subset_missing_xml":class_counts({i for _,i in native_ids-subset_recorded}),
        "native_constant_offset_subset_extra_xml":class_counts({i for _,i in subset_recorded-native_ids}),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-local", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args=parser.parse_args()
    args.cache_local.mkdir(exist_ok=True,parents=True)
    mapping=parse_csv(fetch_verified(args.cache_local,"mapping.csv"))
    labels=parse_csv(fetch_verified(args.cache_local,"SLCvalidation.csv"))
    scenes=[]
    for split in ("val","test"):
        patches=parse_patches(fetch_verified(args.cache_local,split+"_labels.tar.zst"))
        for product,records in sorted(patches.items()):
            row,=[r for r in mapping if r["SLC_product_identifier"]==product]
            source_rows=[r for r in labels if r["SLC_product_identifier"]==product]
            if row["DATA_PARTITION"]!="validation" or not source_rows or any(r["scene_id"]!=row["scene_id"] for r in source_rows):
                raise ValueError("Unexpected source scene or partition")
            scenes.append({"opensar_split":split,"scene_id":row["scene_id"],"source_partition":row["DATA_PARTITION"],"product":product,**audit(records,source_rows)})
    used_sources = ("mapping.csv", "SLCvalidation.csv", "val_labels.tar.zst", "test_labels.tar.zst")
    summary={"sources":{n:{"url":SOURCES[n][0],"sha256":SOURCES[n][1]} for n in used_sources},"scenes":scenes}
    args.summary.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
