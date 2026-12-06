"""Resolve public marine image records to official Sentinel-1 acquisitions."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import runpy

import requests
from shapely.geometry import Point, Polygon, shape
from shapely.ops import unary_union


ROOT = Path(__file__).resolve().parents[1]
DARTIS = "https://doi.pangaea.de/10.1594/PANGAEA.980773?format=textfile"
RAW_GH = "https://raw.githubusercontent.com/"
SINGAPORE = RAW_GH + "Jeevithaswan/SAR-Ship-Detection/7118b933ec51ba17605adc698941a955de9caf23/"
MACVI = RAW_GH + "alemamm/macvi26-thermal-od/f8267f79e9ba85938d7dab719b7ce3606cd28c79/data/"
ASF = "https://api.daac.asf.alaska.edu/services/search/param"
PRODUCT = re.compile(r"S1[ABCD]_IW_GRD[A-Z]_1S[A-Z]{2}_\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_[0-9A-F]{6}_[0-9A-F]{4}")


def public(url, limit, params=None):
    for attempt in range(3):
        try:
            with requests.get(url, params=params, stream=True, auth=lambda request: request,
                              headers={"Accept-Encoding": "identity"}, timeout=(6, 15)) as response:
                response.raise_for_status()
                data = response.raw.read(limit + 1, decode_content=True)
                if len(data) > limit:
                    raise ValueError("Anonymous response exceeds the fixed cap")
                provenance = dict(url=response.url, status=response.status_code, bytes=len(data), sha256=sha256(data).hexdigest())
                return data, provenance
        except requests.RequestException:
            if attempt == 2:
                raise


def dartis(registry, helpers):
    data, provenance = public(DARTIS, 3_000_000)
    body = data.decode("utf-8").split("*/", 1)[1].lstrip()
    rows = list(csv.DictReader(StringIO(body), delimiter="\t"))
    patches = {}
    product_fields = set()
    products = set()
    group_counts = Counter()
    for row in rows:
        patch = row["ID (patch_name)"]
        source_field = row["ID (Sentinel_ID)"]
        ids = set(PRODUCT.findall(source_field))
        if not ids:
            raise ValueError("An advertised DARTIS source field did not yield an official IW GRD identifier")
        products.update(ids)
        product_fields.add(source_field)
        group_counts[row["Image set (subset; oc : oil/coast; ow : ...)"]] += 1
        coordinates = [(float(row[f"Longitude (patch_{corner}_lon)"]), float(row[f"Latitude (patch_{corner}_lat)"]))
                       for corner in ("ul", "ur", "br", "bl")]
        if patch not in patches:
            patches[patch] = Polygon(coordinates)
    coverage = unary_union(list(patches.values()))
    spatial = [name for name, footprint in registry.items() if footprint.intersection(coverage).area > 0]
    dates = {helpers["parse"](name)[1][:8] for name in products}
    registry_dates = {helpers["parse"](name)[1][:8] for name in registry}
    matching = helpers["compare_products"](products, registry)
    return dict(receipt=provenance, table_rows=len(rows), unique_patch_names=len(patches), product_field_values=len(product_fields),
                unique_iw_grd_products=len(products), rows_by_author_subset=dict(group_counts),
                coincident_utc_days=len(dates & registry_dates), nominal_raw_footprints_spatially_intersecting_patches=len(spatial),
                same_year_raw_footprints_intersecting_patches=sum(helpers["parse"](name)[1][:4] == "2019" for name in spatial),
                official_acquisition_match=matching, semantics="oil-slick or background tiles, not vessel truth")


def dates_from_notebook(data):
    notebook = json.loads(data)
    source = "\n".join("".join(cell.get("source", ())) for cell in notebook["cells"])
    block = re.search(r"'expected_dates':\s*\[(.*?)\]", source, re.S)[1]
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", block)
    holdout = set(re.findall(r"\d{4}-\d{2}-\d{2}", re.search(r"'holdout_dates':\s*\[(.*?)\]", source, re.S)[1]))
    scene_fields = dict(platform_prefix="S1A_", flight_direction="ASCENDING", beam_mode="IW", polarization="VV+VH")
    for field, expected in scene_fields.items():
        pattern = rf"'{field}':\s*'{re.escape(expected)}'"
        if not re.search(pattern, source):
            raise ValueError("Release notebook acquisition criteria changed")
    for field, value in dict(relative_path=171, lon_min=103.55, lon_max=104.15, lat_min=1.05, lat_max=1.30).items():
        token = re.search(rf"'{field}':\s*([\d.]+)", source)
        if not token or float(token[1]) != value:
            raise ValueError("Release notebook geographic or orbit criteria changed")
    if len(dates) != len(set(dates)) or dates != sorted(dates) or not holdout <= set(dates):
        raise ValueError("Author date list has duplicates or a holdout date without a scene")
    return dates, holdout


def asf_acquisition(date):
    params = dict(platform="Sentinel-1A", beamMode="IW", processingLevel="GRD_HD", polarization="VV+VH",
                  flightDirection="ASCENDING", relativeOrbit="171",
                  intersectsWith="POLYGON((103.55 1.05,104.15 1.05,104.15 1.30,103.55 1.30,103.55 1.05))",
                  start=date + "T00:00:00Z", end=date + "T23:59:59Z", output="geojson", maxResults=10)
    data, provenance = public(ASF, 100_000, params)
    features = json.loads(data)["features"]
    if len(features) != 1:
        raise ValueError(f"Expected exactly one author-specified product on {date}; received {len(features)}")
    feature, = features
    properties = feature["properties"]
    name = properties["sceneName"]
    if not PRODUCT.fullmatch(name) or str(properties["pathNumber"]) != "171" or not name.startswith("S1A_"):
        raise ValueError("ASF returned an unexpected acquisition")
    return name, shape(feature["geometry"]), provenance


def singapore(registry, helpers):
    notebook, index_receipt = public(SINGAPORE + "02_detection_pipeline/SAR_Ship_Detection_FINAL_Kaggle_V4_1.ipynb", 400_000)
    data, label_receipt = public(SINGAPORE + "results/FINAL_3CLASS_OBJECTS.csv", 7_000_000)
    dates, holdout = dates_from_notebook(notebook)
    with ThreadPoolExecutor(6) as pool:
        products = list(pool.map(asf_acquisition, dates))
    mapped = {f"S{i:02d}_{day.replace('-', '')}": (name, footprint, provenance) for i, (day, (name, footprint, provenance))
              in enumerate(zip(dates, products), 1)}
    rows = list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))
    source_names = {row["scene_id"] for row in rows}
    if not source_names <= set(mapped):
        raise ValueError("The released candidate table references an unresolved scene")
    if any(row["scene_id"] != row["date"] for row in rows):
        raise ValueError("The published candidate date identifiers disagree")
    if any(date.replace("-", "") in scene for date in holdout for scene in source_names):
        raise ValueError("Unexpected annotated release rows from the author's held-out dates")
    linked = {mapped[key][0] for key in source_names}
    official = helpers["compare_products"](linked, registry)
    study_footprint = unary_union([registry[name] for name in registry])
    in_scene = 0
    across_raw_inventory = 0
    for row in rows:
        point = Point(float(row["lon"]), float(row["lat"]))
        in_scene += mapped[row["scene_id"]][1].covers(point)
        across_raw_inventory += study_footprint.covers(point)
    return dict(notebook_receipt=index_receipt, table_receipt=label_receipt, rows=len(rows),
                author_listed_scenes=len(dates), author_held_out_dates=len(holdout), scenes_with_released_candidate_rows=len(linked),
                row_class_counts=dict(Counter(row["final_class_3"] for row in rows)),
                candidate_rows_inside_author_asf_footprint=in_scene, candidate_rows_inside_any_public_raw_footprint=across_raw_inventory,
                asf_reconstructed_products={key: dict(product=name, receipt=provenance) for key,(name,_,provenance) in mapped.items()},
                official_acquisition_match=official, semantics="model outputs; AIS-associated candidates only offer partial external support")


def macvi():
    result = {}
    for split in ("train", "val", "test_empty"):
        data, proof = public(MACVI + f"instances_{split}.json", 1_000_000)
        doc = json.loads(data)
        fields = set().union(*(row.keys() for row in doc["images"]))
        keys = {row["id"]: row["name"] for row in doc["categories"]}
        by_class = Counter(keys[row["category_id"]] for row in doc["annotations"])
        clock_or_geo = [name for name in fields if re.search(r"time|date|geo|lon|lat|gps|acquisition", name, re.I)]
        unique_filenames = {row["file_name"] for row in doc["images"]}
        bare_names = all(re.fullmatch(r"\d{6}\.png", name) for name in unique_filenames)
        result[split] = dict(receipt=proof, frames=len(doc["images"]), boxes=len(doc["annotations"]),
                             fields=sorted(fields), datetime_geographic_or_acquisition_fields=clock_or_geo,
                             bare_serial_filenames=bare_names, box_counts=dict(by_class))
    return result


def run(cache):
    helpers = runpy.run_path(str(ROOT / "sarfish_holdout_honduras_reference" / "probe.py"))
    registry = helpers["registry"](cache)
    with ThreadPoolExecutor(3) as pool:
        focused = pool.submit(dartis, registry, helpers)
        detection = pool.submit(singapore, registry, helpers)
        optical = pool.submit(macvi)
        return dict(raw_registry_size=len(registry), dartis=focused.result(), singapore=detection.result(),
                    macvi=optical.result(), new_native_echo_bytes=0, formal_confirmation_scored=False)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(run(args.cache), indent=2, allow_nan=False) + "\n", encoding="utf-8")
