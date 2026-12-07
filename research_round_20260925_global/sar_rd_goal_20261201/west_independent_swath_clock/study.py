"""Read independent public optical/thermal swath catalogues for two exact West dates."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import requests
from shapely.geometry import Polygon, shape


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
SLC = {"2020-08-24": "G1931455982-ASF", "2020-09-10": "G1939428191-ASF"}
PRODUCTS = ("VNP02DNB", "VJ102DNB", "MOD021KM", "MYD021KM")
S3 = {"S3_OLCI": "OL_1_EFR", "S3_SLSTR": "SL_1_RBT"}
ROLE_SOURCE = PUBLIC / "west_mixed_canonical_recall_capacity/results.json"
JSC = PUBLIC / "iss_optical_overlap_probe"
sys.path.insert(0, str(JSC))
JSC_METHOD = runpy.run_path(str(JSC / "probe.py"))


def read(url, params, limit=150_000):
    with requests.get(url, params=params, stream=True, auth=lambda req: req, timeout=(6, 18)) as response:
        response.raise_for_status()
        body = response.raw.read(limit + 1, decode_content=True)
        if len(body) > limit:
            raise ValueError("Public catalogue response exceeded its bound")
        return json.loads(body), {"url": response.url, "body_bytes": len(body), "sha256": sha256(body).hexdigest(),
                                  "http_status": response.status_code, "cmr_hits": response.headers.get("CMR-Hits")}


def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def iso(instant):
    return instant.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def cmr_polygon(entry):
    if not entry.get("polygons"):
        return None
    polygons = []
    for part in entry["polygons"]:
        coordinates = iter(map(float, part[0].split()))
        polygons.append(Polygon((lon, lat) for lat, lon in zip(coordinates, coordinates)))
    # Each CMR listed component is retained. No replacement by a bounding hull.
    from shapely.ops import unary_union
    return unary_union(polygons)


def parent(date):
    response, proof = read(CMR, {"concept_id": SLC[date]}, 18_000)
    row, = response["feed"]["entry"]
    if row["id"] != SLC[date] or row["time_start"][:10] != date:
        raise ValueError("The pinned original SLC product changed")
    footprint = cmr_polygon(row)
    if footprint is None or footprint.is_empty or not footprint.is_valid:
        raise ValueError("Missing authoritative original SLC footprint")
    return date, utc(row["time_start"]), utc(row["time_end"]), footprint, proof


def typed_rows(scene, source, near):
    date, start, end, footprint, _ = scene
    begin = iso(start - timedelta(minutes=15)) if near else date + "T00:00:00.000Z"
    stop = iso(end + timedelta(minutes=15)) if near else date + "T23:59:59.999Z"
    if source in PRODUCTS:
        query = {"short_name": source, "bounding_box": ",".join(map(str, footprint.bounds)),
                 "temporal": begin + "," + stop, "page_size": 100}
        result, proof = read(CMR, query)
        entries = result["feed"]["entry"]
        if proof["cmr_hits"] is None or int(proof["cmr_hits"]) != len(entries):
            raise ValueError("Incomplete returned CMR swath rows")
        rows = [(row["producer_granule_id"], row["time_start"], row["time_end"], cmr_polygon(row)) for row in entries]
    else:
        query = {"$select": "Name,GeoFootprint,ContentDate", "$top": 100,
                 "$filter": "Collection/Name eq 'SENTINEL-3' "
                 + f"and contains(Name,'{S3[source]}') and ContentDate/Start le {stop} and ContentDate/End ge {begin} "
                 + f"and OData.CSC.Intersects(area=geography'SRID=4326;{footprint.wkt}')"}
        result, proof = read(CDSE, query)
        entries = result["value"]
        if result.get("@odata.nextLink") or len(entries) >= 100:
            raise ValueError("Incomplete returned Sentinel-3 product rows")
        rows = [(x["Name"], x["ContentDate"]["Start"], x["ContentDate"]["End"],
                 shape(x["GeoFootprint"]) if x["GeoFootprint"] else None) for x in entries]
    matched = []
    for uid, first, last, poly in rows:
        if poly is None or poly.is_empty or not poly.is_valid or poly.intersection(footprint).area <= 0:
            continue
        gap = max((utc(first) - end).total_seconds(), (start - utc(last)).total_seconds(), 0)
        matched.append({"id": uid, "utc": [first, last], "gap_to_radar_seconds": gap})
    return {"clock_scope_utc": [begin, stop], "catalogue_rows": len(rows),
            "empty_or_invalid_footprint_rows": sum(poly is None or poly.is_empty or not poly.is_valid for _, _, _, poly in rows),
            "catalogue_positive_geography": sorted(matched, key=lambda x: x["id"]), "receipt": proof}


def run():
    with ThreadPoolExecutor(8) as pool:
        scenes = list(pool.map(parent, SLC))
        tasks = [(se, source, near) for se in scenes for source in (*PRODUCTS, *S3) for near in (True, False)]
        rows = list(pool.map(lambda params: typed_rows(*params), tasks))
        photos = {date: (date, start, end, footprint, list(JSC_METHOD["intersecting_tiles"](footprint, 7)))
                  for date, start, end, footprint, _ in scenes}
        keys = sorted({tile for area in photos.values() for tile in area[4]})
        if len(keys) > 10:
            raise ValueError("The JSC query exceeded the approved tile count")
        tiles = dict(zip(keys, pool.map(lambda x: JSC_METHOD["tile"](*x, limit=120_000), keys), strict=True))
    if any(meta["status"] != 200 or meta["truncated"] for meta, _ in tiles.values()):
        raise ValueError("An expected JSC tile could not be read in full")
    products = {date: {} for date in SLC}
    for (scene, source, near), receipt in zip(tasks, rows, strict=True):
        products[scene[0]].setdefault(source, {})["near" if near else "whole_utc_day"] = receipt
    summary = {date: JSC_METHOD["compare"](area, tiles) for date, area in photos.items()}
    roles = json.loads(ROLE_SOURCE.read_bytes())["baseline"]["days"]
    if [roles[d.replace("-", "")]["unmatched"] for d in SLC] != [21, 156]:
        raise ValueError("Original two ordinary unresolved-alarm counts changed")
    return {"parents": {date: {"cmr": proof, "original_utc": [iso(start), iso(end)],
                             "ordinary_unmatched_alarms": roles[date.replace("-", "")]["unmatched"]}
                        for date, start, end, _, proof in scenes},
            "independent_swath_queries": products, "JSC_map_georeferenced_subset": summary,
            "JSC_map_tiles": {"/".join(map(str, key)): dict(meta, raw_features=sum(len(v) for _, _, v in layers))
                              for key, (meta, layers) in tiles.items()},
            "read_optical_pixels": 0, "read_new_radar_waveforms": 0,
            "individual_alarm_positions_accessed": 0, "confirmed_new_identities": 0,
            "formal_scored_water_km2": 0}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
