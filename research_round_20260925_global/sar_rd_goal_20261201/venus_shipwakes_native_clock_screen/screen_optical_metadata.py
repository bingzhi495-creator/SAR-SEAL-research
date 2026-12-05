"""Read approved public catalogue caches and bounded anonymous optical metadata."""

import argparse
import hashlib
import json
import re
import struct
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import requests
from shapely import make_valid
from shapely.geometry import Polygon, box, shape

ZENODO = "https://zenodo.org/api/records"
GEODES = "https://geodes-portal.cnes.fr/api/stac"
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items"
ASHDOD = (34.55, 31.78, 34.70, 31.91)
DENVER = (-105.2, 39.6, -104.8, 39.9)
DF54_DAY = "2023-06-27"
STAC_RANGE = ("2023-06-27T03:41:27Z", "2023-06-27T03:48:00Z")
ACQUISITION = re.compile(r"\d{8}T\d{6}")
CLOCK = "%Y%m%dT%H%M%S"
SAFE_ID = re.compile(r"(S2[AB]_MSIL2A_(\d{8}T\d{6})_N\d{4}_R\d{3}_(T[A-Z0-9]{5})_\d{8}T\d{6})")
DIR_HEADER = struct.Struct("<4s6H3I5H2I")


def read_public(url, limit, params=None, body=None, byte_range=None):
    headers = {"Accept-Encoding": "identity"}
    if byte_range:
        headers["Range"] = byte_range
    method = "POST" if body is not None else "GET"
    with requests.request(
        method, url, params=params, json=body, headers=headers,
        auth=lambda request: request, timeout=(8, 15), stream=True,
    ) as response:
        payload = bytearray()
        for block in response.iter_content(16384):
            payload.extend(block)
            if len(payload) > limit:
                raise ValueError(f"{url} exceeds the {limit}-byte cap")
        receipt = {
            "url": response.url,
            "status": response.status_code,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "content_range": response.headers.get("Content-Range"),
        }
        if body is not None:
            receipt["search"] = body
        return bytes(payload), receipt


def raw_inventory(catalogue_cache):
    names = {}
    for path in sorted(catalogue_cache.glob("cmr*.json")):
        names.update(json.loads(path.read_text(encoding="utf-8-sig")))
    if len(names) != 144:
        raise ValueError("Expected 144 ordinary CMR parent entries")
    entry = json.loads((catalogue_cache / "cdse_20250331T094256.json").read_text(encoding="utf-8-sig"))["value"][0]
    geoms = {
        name: [make_valid(Polygon(points)) for points in item["points"]]
        for name, item in names.items()
    }
    geoms[entry["Name"].removesuffix(".SAFE")] = [make_valid(shape(entry["GeoFootprint"]))]
    return geoms


def vdvraw(geoms):
    source = f"{ZENODO}/13897485/files/COCO_ASH_vessels_final_v02.json/content"
    raw, receipt = read_public(source, 2_350_000)
    if receipt["status"] != 200:
        raise ValueError(receipt)
    coco = json.loads(raw)
    days = [re.search(r"_(\d{8})_", item["file_name"])[1] for item in coco["images"]]
    ash_parents = sorted(name for name, geom in geoms.items() if any(p.intersects(box(*ASHDOD)) for p in geom))
    return {
        "receipt": receipt, "images": len(days), "annotations": len(coco["annotations"]),
        "unique_days": len(set(days)), "first_day": min(days), "last_day": max(days),
        "ashdod_raw_parents": ash_parents,
        "matched_acquisition_days": sorted(set(days).intersection(ACQUISITION.search(p)[0][:8] for p in ash_parents)),
    }


def wake_pairs(geoms):
    source = f"{ZENODO}/7947694/files/ShipWakes.zip/content"
    start, end = 99_690_419, 99_999_426
    raw, receipt = read_public(source, 320_000, byte_range=f"bytes={start}-{end}")
    if receipt["status"] != 206 or len(raw) != end - start + 1:
        raise ValueError(receipt)
    pos = 0
    products = Counter()
    members = 0
    annotation_members = 0
    while raw[pos:pos + 4] == b"PK\x01\x02":
        name_length, extra_length, comment_length = struct.unpack_from("<HHH", raw, pos + 28)
        start_name = pos + DIR_HEADER.size
        name = raw[start_name:start_name + name_length].decode("utf-8")
        pos = start_name + name_length + extra_length + comment_length
        members += 1
        if name.startswith("ShipWakes/annotations/") and name.endswith(".json"):
            annotation_members += 1
            match = SAFE_ID.search(name)
            if match is None:
                raise ValueError("An annotation name is missing its SAFE clock")
            products[match.groups()] += 1
    if raw[pos:pos + 4] != b"PK\x05\x06":
        raise ValueError("Missing end of central directory")
    expected = struct.unpack_from("<H", raw, pos + 10)[0]
    if members != expected or pos + 22 + struct.unpack_from("<H", raw, pos + 20)[0] != len(raw):
        raise ValueError("Incomplete central directory")
    by_day = defaultdict(list)
    for name in geoms:
        by_day[ACQUISITION.search(name)[0][:8]].append(name)
    pairs = []
    for (product, timestamp, tile), n_annotations in sorted(products.items()):
        for name in sorted(by_day[timestamp[:8]]):
            optical = datetime.strptime(timestamp, CLOCK)
            raw_start, raw_end = [datetime.strptime(t, CLOCK) for t in ACQUISITION.findall(name)[:2]]
            separation = max((raw_start - optical).total_seconds(), (optical - raw_end).total_seconds(), 0)
            pairs.append({
                "product": product, "tile": tile, "annotation_files": n_annotations,
                "raw_parent": name, "signed_optical_minus_raw_start_seconds": (optical - raw_start).total_seconds(),
                "gap_outside_raw_slice_seconds": separation,
            })
    return {
        "receipt": receipt, "range_requested": f"bytes={start}-{end}", "members": members,
        "annotation_members": annotation_members, "product_count": len(products),
        "days": len({timestamp[:8] for _, timestamp, _ in products}),
        "first": min(timestamp for _, timestamp, _ in products),
        "last": max(timestamp for _, timestamp, _ in products),
        "same_day_pairs": pairs, "pairs_within_180_seconds": sum(p["gap_outside_raw_slice_seconds"] <= 180 for p in pairs),
    }


def cnes_result(name, collection, geometry, acquisition=None):
    if acquisition:
        body = {
            "page": 1, "limit": 2, "bbox": list(geometry),
            "query": {
                "dataset": {"in": [collection]},
                "start_datetime": {"gte": acquisition[0], "lte": acquisition[1]},
            },
        }
        raw, receipt = read_public(f"{GEODES}/items", 85_000, body=body)
    else:
        params = {"bbox": ",".join(map(str, geometry)), "limit": "2"}
        raw, receipt = read_public(f"{GEODES}/collections/{collection}/items", 85_000, params=params)
    try:
        response = json.loads(raw)
    except ValueError:
        response = {}
    return name, {
        "receipt": receipt, "context": response.get("context"),
        "items": [
            {"id": item["id"], "identifier": item["properties"].get("identifier"),
             "start_datetime": item["properties"].get("start_datetime")}
            for item in response.get("features", [])
        ],
    }


def optical_footprint(pair, geoms):
    platform, _, acq, *_ = pair["product"].split("_")
    day = acq[:8]
    tile = pair["tile"][1:]
    item_id = f"{platform}_{tile}_{day}_0_L2A"
    raw, receipt = read_public(f"{EARTH_SEARCH}/{item_id}", 120_000)
    result = {"receipt": receipt}
    if receipt["status"] == 200:
        feature = json.loads(raw)
        clock = datetime.fromisoformat(feature["properties"]["datetime"].replace("Z", "+00:00")).replace(tzinfo=None)
        raw_start, raw_end = [datetime.strptime(s, CLOCK) for s in ACQUISITION.findall(pair["raw_parent"])[:2]]
        footprint = make_valid(shape(feature["geometry"]))
        result.update({
            "item_id": feature["id"],
            "clock": feature["properties"]["datetime"],
            "gap_outside_raw_slice_seconds": max((raw_start - clock).total_seconds(), (clock - raw_end).total_seconds(), 0),
            "footprint_intersects_raw": any(p.intersects(footprint) for p in geoms[pair["raw_parent"]]),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalogue_cache", type=Path, help="Ordinary 145-parent RFInject catalogue cache")
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--read-vdvraw", action="store_true", help="Repeat the separately verified 2.3 MB author JSON read")
    args = parser.parse_args()
    geoms = raw_inventory(args.catalogue_cache)
    queries = [
        ("ash_vm1_spatial", "THEIA_VENUS_VM1_L1C", ASHDOD, None),
        ("ash_vm5_spatial", "THEIA_VENUS_VM5_L1C", ASHDOD, None),
        ("ash_vm5_burst", "THEIA_VENUS_VM5_L1C", ASHDOD, STAC_RANGE),
        ("ash_vm5_day", "THEIA_VENUS_VM5_L1C", ASHDOD, (f"{DF54_DAY}T00:00:00Z", f"{DF54_DAY}T23:59:59Z")),
        ("denver_vm5_spatial_control", "THEIA_VENUS_VM5_L1C", DENVER, None),
        ("denver_vm5_acquisition_control", "THEIA_VENUS_VM5_L1C", DENVER, ("2023-11-06T17:00:00Z", "2023-11-06T18:00:00Z")),
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        vdv = pool.submit(vdvraw, geoms) if args.read_vdvraw else None
        wakes = pool.submit(wake_pairs, geoms)
        cnes_futures = [pool.submit(cnes_result, *query) for query in queries]
        wakes = wakes.result()
        items = [pool.submit(optical_footprint, pair, geoms) for pair in wakes["same_day_pairs"]]
        for pair, item in zip(wakes["same_day_pairs"], items):
            try:
                pair["optical_geometry"] = item.result()
            except requests.RequestException as error:
                pair["optical_geometry"] = {"retrieval_error": type(error).__name__}
        cnes = dict(future.result() for future in cnes_futures)
        result = {
            "raw_parent_count": len(geoms), "vdvraw": vdv.result() if vdv else None, "shipwakes": wakes, "geodes": cnes,
            "raw_products_on_suez_paper_date_20210324": sum("20210324" in n for n in geoms),
        }
    args.receipt.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

