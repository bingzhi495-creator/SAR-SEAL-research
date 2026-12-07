"""Audit geographically held-out OpenSAR label support without reading any radar arrays."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import runpy
import tarfile
from xml.etree import ElementTree as ET

from pyproj import Transformer
from shapely.ops import transform, unary_union
import zstandard


HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "opensar_full_split_end_to_end_admission"
AUDIT = runpy.run_path(str(BASE / "study.py"))
ORIGINAL = json.loads((BASE / "receipt.json").read_text(encoding="utf-8"))
BANDS = (0, 10_000, 25_000)
CSV_SHA = "ad4b99a7a08a6d09e9dff3a7b0be26e2f315975ccaadfcc11607ea502ab0cf08"


def cache_labels(fold):
    source = ORIGINAL["fold_statistics"][fold]["source"]
    raw, receipt = AUDIT["public"](source["source"], source["bytes"])
    if raw is None or receipt["bytes"] != source["bytes"] or receipt["sha256"] != source["sha256"]:
        raise ValueError(f"Published label archive changed: {fold}")
    labels = {}
    with zstandard.ZstdDecompressor().stream_reader(BytesIO(raw)) as payload, tarfile.open(fileobj=payload, mode="r|") as entries:
        for entry in entries:
            if not entry.isfile():
                continue
            match = re.fullmatch(r"labels/DB_OPENSAR_VD_(\d+)\.xml", entry.name)
            if not match or match[1] in labels or entry.size > 70_000:
                raise ValueError("Unexpected XML or duplicate")
            labels[match[1]] = ET.parse(entries.extractfile(entry)).getroot()
    if len(labels) != ORIGINAL["fold_statistics"][fold]["xml_count"]:
        raise ValueError(f"Archived label count changed: {fold}")
    return labels


def label_key(swath, lat, lon):
    return swath, f"{float(lat):.7f}", f"{float(lon):.7f}"


def test_identities(upstream, products):
    raw = upstream.read_bytes()
    if len(raw) != 5_637_279 or sha256(raw).hexdigest() != CSV_SHA:
        raise ValueError("Expected the original open ESA SLCvalidation.csv")
    output = {product: {} for product in products}
    for row in csv.DictReader(raw.decode("utf-8-sig").splitlines()):
        product = row["SLC_product_identifier"]
        if product not in output:
            continue
        key = label_key(row["swath_index"], row["detect_lat"], row["detect_lon"])
        item = row["detect_id"], row["is_vessel"].upper(), row["confidence"].upper()
        earlier = output[product].setdefault(key, item)
        if earlier != item:
            raise ValueError("Conflicting original identities at the same source coordinate")
    return output


def coverage(fit_polygons, crop_entries):
    targets = [polygon.centroid for _, _, polygon in crop_entries]
    lon = sum(point.x for point in targets) / len(targets)
    lat = sum(point.y for point in targets) / len(targets)
    aeqd = Transformer.from_crs(4326, f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m", always_xy=True)
    nearby = unary_union([transform(aeqd.transform, polygon) for polygon in fit_polygons])
    distances = [transform(aeqd.transform, polygon).distance(nearby) for _, _, polygon in crop_entries]
    equal = AUDIT["EQUAL"]
    fit_equal = unary_union([transform(equal.transform, polygon) for polygon in fit_polygons])
    test_equal = unary_union([transform(equal.transform, polygon) for _, _, polygon in crop_entries])
    return distances, {
        "test_crop_union_km2": test_equal.area / 1e6,
        "test_overlapping_train_or_val_crop_union_km2": test_equal.intersection(fit_equal).area / 1e6,
    }


def summarize(entries, distances, review, upstream, buffer_m):
    counts = Counter()
    identity_sets = defaultdict(set)
    for (ident, xml, _), distance in zip(entries, distances, strict=True):
        if distance <= buffer_m:
            continue
        counts["all_crops"] += 1
        indexed = all(xml.findtext(f".//{tag}", "").isdigit() for tag in ("L0_burst_id", "L1_burst_id"))
        counts["both_burst_indices_crops"] += indexed
        quality = "VH" in review.get(ident, ()) and indexed
        counts["quality_VH_both_indices_crops"] += quality
        roles_here = set()
        for obj in xml.findall(".//List_of_ships/Ship"):
            role = AUDIT["flag_kind"](obj.findtext("Is_Vessel"))
            if role == "missing":
                continue
            roles_here.add(role)
            counts[f"{role}_XML_records"] += 1
            confidence = obj.findtext("Confidence", "").upper()
            swath = xml.findtext(".//SLCSwath")
            key = label_key(swath, obj.findtext("Centroid_Position/Latitude"), obj.findtext("Centroid_Position/Longitude"))
            source = upstream.get(key)
            expected = obj.findtext("Is_Vessel", "").upper(), confidence
            if source is None or source[1:] != expected:
                counts[f"{role}_records_without_exact_source_match"] += 1
                continue
            if not source[0]:
                raise ValueError("Matched source ID is empty")
            identity_sets[f"{role}_all"].add(source[0])
            if confidence not in {"HIGH", "MEDIUM"} or not indexed or obj.find("BoundingBox_RC_Local") is None:
                continue
            identity_sets[f"{role}_high_medium_box_both_indices"].add(source[0])
            if quality:
                identity_sets[f"{role}_high_medium_box_in_quality_VH"].add(source[0])
        for role in roles_here:
            counts[f"{role}_crops"] += 1
            if quality:
                counts[f"quality_VH_crops_with_{role}"] += 1
    for role in ("vessel", "explicit_nonship"):
        for stage in ("all", "high_medium_box_both_indices", "high_medium_box_in_quality_VH"):
            counts[f"{role}_distinct_source_ID_{stage}"] = len(identity_sets[f"{role}_{stage}"])
    for stage in ("all", "high_medium_box_both_indices", "high_medium_box_in_quality_VH"):
        if identity_sets[f"vessel_{stage}"] & identity_sets[f"explicit_nonship_{stage}"]:
            raise ValueError("A source identity has conflicting roles")
    return dict(sorted(counts.items()))


def run(upstream):
    survey = {"revision": ORIGINAL["revision"], "source_CSV_sha256": CSV_SHA, "radar_arrays_read": 0,
              "labels_read_bytes": 743_432, "known_search_area_km2": 0, "new_scoring": False, "test_scenes": {}}
    folds = ("train", "val", "test")
    with ThreadPoolExecutor(max_workers=4) as workers:
        review_task = workers.submit(AUDIT["read_review"])
        trees = dict(zip(folds, workers.map(cache_labels, folds), strict=True))
        review, proof, _ = review_task.result()
    if proof["sha256"] != ORIGINAL["quality_CSV"]["sha256"]:
        raise ValueError("Unexpected author visibility selection")
    fold_products = {fold: {xml.findtext(".//SARProduct") for xml in trees[fold].values()} for fold in folds}
    parsed = {fold: [AUDIT["identifier"](product) for product in fold_products[fold]] for fold in folds}
    if any(AUDIT["fold_overlap"](old, new) for fold in ("train", "val") for old in parsed[fold] for new in parsed["test"]):
        raise ValueError("Test and train/validation share an acquisition")
    identities = test_identities(upstream, fold_products["test"])
    fit_polys = [AUDIT["sample_geometry"](xml) for fold in ("train", "val") for xml in trees[fold].values()]
    by_product = defaultdict(list)
    for ident, xml in trees["test"].items():
        by_product[xml.findtext(".//SARProduct")].append((ident, xml, AUDIT["sample_geometry"](xml)))
    for product, entries in sorted(by_product.items()):
        distances, footprint = coverage(fit_polys, entries)
        survey["test_scenes"][product] = footprint | {"all_crops": len(entries), "strictly_outside_m": {
            str(margin): summarize(entries, distances, review["test"], identities[product], margin) for margin in BANDS
        }}
    return survey


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("upstream_csv", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = HERE / "receipt.json"
    if path.exists() != args.verify:
        parser.error("Use --verify to compare with an existing receipt")
    encoded = (json.dumps(run(args.upstream_csv), indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.verify:
        if path.read_bytes() != encoded:
            raise ValueError("Geometry or independent identity recount differs")
    else:
        with path.open("xb") as fd:
            fd.write(encoded)
    print(sha256(encoded).hexdigest())


if __name__ == "__main__":
    main()
