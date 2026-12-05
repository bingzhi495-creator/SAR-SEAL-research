"""Audit Syke's complete public manual optical release against cached native RAW geometry."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile

import requests
from shapely.geometry import Polygon, shape

ZENODO = "https://zenodo.org/api/records/15019034"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
PRODUCT = re.compile(
    r"S2[AB]_MSIL1C_\d{8}T\d{6}_N\d+_R\d+_T\w+_\d{8}T\d{6}\.SAFE"
)
FILE_NAMES = {"34VEM.gpkg", "35VLG.gpkg", "34VEN.gpkg", "34VER.gpkg", "34WFT.gpkg"}
SOURCE_LIMIT = 3_000_000


def public_read(url, maximum, params=None):
    with requests.get(
        url, params=params, timeout=20, auth=lambda request: request, stream=True
    ) as response:
        response.raise_for_status()
        body = response.raw.read(maximum + 1, decode_content=True)
    if len(body) > maximum:
        raise ValueError("Public response exceeded its byte limit")
    return body


def inspect_gpkg(entry):
    name = entry["key"]
    body = public_read(entry["links"]["self"], entry["size"])
    if len(body) != entry["size"] or f"md5:{hashlib.md5(body).hexdigest()}" != entry["checksum"]:
        raise ValueError(f"Unexpected public GeoPackage bytes for {name}")
    with tempfile.NamedTemporaryFile(suffix=".gpkg", delete=False) as temporary:
        temporary.write(body)
        path = Path(temporary.name)
    try:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        try:
            table_names = connection.execute(
                "SELECT table_name FROM gpkg_contents WHERE data_type='features'"
            ).fetchall()
            layers = {}
            for (table,) in table_names:
                table_identifier = '"' + table.replace('"', '""') + '"'
                layers[table] = connection.execute(
                    f"SELECT COUNT(*) FROM {table_identifier}"
                ).fetchone()[0]
        finally:
            connection.close()
    finally:
        path.unlink()
    return name, {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "layers": layers}


def raw_catalogue(cache):
    products = {}
    for index in range(15):
        chunk = json.loads((cache / f"cmr{index}.json").read_bytes())
        if chunk.keys() & products.keys():
            raise ValueError("Duplicate RAW product in CMR")
        products.update({name: Polygon(value["points"][0]) for name, value in chunk.items()})
    if len(products) != 144:
        raise ValueError("Unexpected CMR cohort size")
    fallback = json.loads((cache / "cdse_20250331T094256.json").read_bytes())["value"][0]
    products[fallback["Name"].removesuffix(".SAFE")] = shape(fallback["GeoFootprint"])
    return products


def raw_clock(value):
    return datetime.strptime(value, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def optical_clock(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def screen(optical, raw):
    geographic = set()
    geographic_pairs = 0
    same_day_pairs = []
    simultaneous = 0
    minimum_geographic_gap = None
    for item in optical:
        optical_time = optical_clock(item["ContentDate"]["Start"])
        footprint = shape(item["GeoFootprint"])
        for raw_name, raw_footprint in raw.items():
            start, stop = (raw_clock(value) for value in raw_name.split("_")[5:7])
            shared = footprint.intersection(raw_footprint).area > 0
            gap = max((start - optical_time).total_seconds(), (optical_time - stop).total_seconds(), 0)
            if shared:
                geographic.add(raw_name)
                geographic_pairs += 1
                simultaneous += gap == 0
                if minimum_geographic_gap is None or gap < minimum_geographic_gap:
                    minimum_geographic_gap = gap
            if optical_time.date() == start.date():
                same_day_pairs.append({
                    "optical_product": item["Name"],
                    "optical_utc": item["ContentDate"]["Start"],
                    "raw_product": raw_name,
                    "seconds_from_raw_close": gap,
                    "footprint_overlap": shared,
                })
    return {
        "product_pairs_compared": len(optical) * len(raw),
        "raw_parents_with_footprint_overlap_at_any_date": len(geographic),
        "footprint_overlap_pairs_at_any_date": geographic_pairs,
        "geographic_raw_parent_short_ids": sorted(name.rsplit("_", 1)[-1] for name in geographic),
        "minimum_seconds_to_raw_interval_among_geographic_pairs": minimum_geographic_gap,
        "same_utc_date_pairs": same_day_pairs,
        "simultaneous_positive_area_matches": simultaneous,
    }



def screen_cdse_raw(optical):
    tolerance = timedelta(seconds=180)

    def literal(time):
        return time.isoformat(timespec="milliseconds").replace("+00:00", "Z")

    def fetch(interval_centers):
        intervals = " or ".join(
            f"(ContentDate/Start le {literal(center + tolerance)} "
            f"and ContentDate/End ge {literal(center - tolerance)})"
            for center in interval_centers
        )
        params = {
            "$select": "Name,GeoFootprint,ContentDate",
            "$filter": "Collection/Name eq 'SENTINEL-1' and contains(Name,'_RAW__') "
            f"and ({intervals})",
            "$top": 1000,
        }
        body = public_read(CDSE, 100_000, params)
        response = json.loads(body)
        if response.get("@odata.nextLink") or len(response["value"]) >= 1000:
            raise ValueError("Unexpected CDSE RAW catalogue pagination")
        receipt = {
            "first_optical_clock_utc": literal(interval_centers[0]),
            "last_optical_clock_utc": literal(interval_centers[-1]),
            "optical_clock_count": len(interval_centers),
            "raw_rows": len(response["value"]),
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        }
        return response["value"], receipt

    centers = sorted({optical_clock(item["ContentDate"]["Start"]) for item in optical})
    batches = [centers[index : index + 4] for index in range(0, len(centers), 4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = list(pool.map(fetch, batches))
    products = {row["Name"]: row for rows, _ in pages for row in rows}
    overlaps = []
    near_time_pairs = 0
    near_time_missing_footprint_pairs = 0
    for row in products.values():
        start = optical_clock(row["ContentDate"]["Start"])
        stop = optical_clock(row["ContentDate"]["End"])
        for item in optical:
            center = optical_clock(item["ContentDate"]["Start"])
            if not start - tolerance <= center <= stop + tolerance:
                continue
            near_time_pairs += 1
            if not row["GeoFootprint"]:
                near_time_missing_footprint_pairs += 1
                continue
            if shape(row["GeoFootprint"]).intersection(shape(item["GeoFootprint"])).area > 0:
                overlaps.append({
                    "raw_product": row["Name"],
                    "optical_product": item["Name"],
                    "seconds_from_nearest_raw_interval": max(
                        (start - center).total_seconds(), (center - stop).total_seconds(), 0
                    ),
                })
    return {
        "raw_modes": "all CDSE-listed S1 RAW",
        "query_time_padding_seconds": int(tolerance.total_seconds()),
        "query_receipts": [receipt for _, receipt in pages],
        "global_raw_products_in_query_intervals": len(products),
        "near_time_pairs": near_time_pairs,
        "near_time_pairs_missing_raw_footprint": near_time_missing_footprint_pairs,
        "near_time_geographic_overlaps": overlaps,
    }


def audit(cache):
    zenodo_body = public_read(ZENODO, 50_000)
    version = json.loads(zenodo_body)
    files = version["files"]
    if (
        set(f["key"] for f in files) != FILE_NAMES
        or sum(f["size"] for f in files) > SOURCE_LIMIT
        or version["metadata"]["license"]["id"] != "cc-by-4.0"
    ):
        raise ValueError("Unexpected version inventory")
    product_names = sorted(set(PRODUCT.findall(version["metadata"]["description"])))
    params = {
        "$select": "Name,GeoFootprint,ContentDate",
        "$filter": "Collection/Name eq 'SENTINEL-2' and Name in ("
        + ",".join(repr(name) for name in product_names)
        + ")",
        "$top": 100,
    }
    optical_body = public_read(CDSE, 60_000, params)
    optical = json.loads(optical_body)["value"]
    if len(optical) != len(product_names) or {item["Name"] for item in optical} != set(product_names):
        raise ValueError("CDSE did not return every pinned optical source product")
    with ThreadPoolExecutor(max_workers=5) as pool:
        files_audit = dict(pool.map(inspect_gpkg, files))
    table_keys = {
        (Path(name).stem, layer)
        for name, info in files_audit.items()
        for layer in info["layers"]
    }
    catalogue_keys = {(name.split("_")[5][1:], name.split("_")[2][:8]) for name in product_names}
    raw = raw_catalogue(cache)
    return {
        "sources": {
            "zenodo_version": ZENODO,
            "zenodo_doi": version["doi"],
            "zenodo_metadata_bytes": len(zenodo_body),
            "data_license": "CC BY 4.0",
            "optical_metadata_url": CDSE,
            "optical_metadata_bytes": len(optical_body),
            "optical_metadata_sha256": hashlib.sha256(optical_body).hexdigest(),
        },
        "optical_products": len(optical),
        "optical_utc_dates": len({item["ContentDate"]["Start"][:10] for item in optical}),
        "native_parent_products": len(raw),
        "feature_layer_count": len(table_keys),
        "total_manual_optical_boxes": sum(sum(info["layers"].values()) for info in files_audit.values()),
        "total_geopackage_bytes": sum(info["bytes"] for info in files_audit.values()),
        "catalogued_tile_dates_without_annotation_layer": sorted(catalogue_keys - table_keys),
        "annotation_tile_dates_without_exact_catalogued_tile_date": sorted(table_keys - catalogue_keys),
        "sources_by_tile": files_audit,
        **screen(optical, raw),
        "full_cdse_raw_clock_screen": screen_cdse_raw(optical),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(args.cache), indent=2, sort_keys=True) + "\n", encoding="utf-8")
