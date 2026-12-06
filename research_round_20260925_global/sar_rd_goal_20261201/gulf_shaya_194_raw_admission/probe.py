"""Audit a complete public Gulf chip manifest against ordinary RFInject inventory."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import re
from urllib.parse import urlsplit

import requests
from shapely.geometry import Polygon, shape
from shapely.ops import nearest_points


HF = "https://huggingface.co/api/datasets/mshaya/sar-ship-gulf/revision/820ae84a00677d535c4db315adffb129b0d4a835"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
CDSE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
RF = "https://huggingface.co/buckets/ESA-philab/RFInject-v1-L0/resolve/"
PARENT = re.compile(r"S1[ABCD]_IW_GRD[HM]_1S(?:DV|DH|SV|SH)_\d{8}T\d{6}_\d{8}T\d{6}_\d{6}_[0-9A-F]{6}_[0-9A-F]{4}")
PICKS = [
    ("densest", "G3283060386-ASF", "G3283055595-ASF", "97d4b27b-fda2-4932-bc41-774a81c65b9d"),
    ("nearest_in_time", "G3319289906-ASF", "G3319302944-ASF", "cd092d8d-11c2-44a6-9847-66f22c67c623"),
]


def get(url, cap, params=None, prefix=None):
    headers = {"Accept-Encoding": "identity"}
    if prefix:
        headers["Range"] = f"bytes=0-{prefix - 1}"
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url, params=params, timeout=(7, 13), stream=True, headers=headers,
                         allow_redirects=False) as response:
            data = response.raw.read(cap, decode_content=True)
            destination = response.headers.get("Location", "")
            return data, {"request": response.url, "status": response.status_code, "bytes": len(data),
                          "sha256": sha256(data).hexdigest(), "content_range": response.headers.get("Content-Range"),
                          "redirect_host": urlsplit(destination).hostname}, destination


def get_json(url, cap, params=None):
    body, receipt, _ = get(url, cap + 1, params=params)
    assert receipt["status"] == 200 and len(body) <= cap
    return json.loads(body), receipt


def science_metadata(concept):
    j, receipt = get_json(CMR, 15_000, {"concept_id": concept})
    entry, = j["feed"]["entry"]
    assert entry["id"] == concept and "-METADATA_" not in entry["title"]
    return entry, receipt


def polygon(entry):
    coordinates = [float(t) for t in entry["polygons"][0][0].split()]
    return Polygon(zip(coordinates[1::2], coordinates[::2])).buffer(0)


def timestamp(value):
    return datetime.strptime(value.upper(), "%Y%m%dT%H%M%S")


def pair(which, grd_id, raw_id, cdse_id, counts, available):
    grd, grd_receipt = science_metadata(grd_id)
    raw, raw_receipt = science_metadata(raw_id)
    cds, cdse_receipt = get_json(f"{CDSE}({cdse_id})", 15_000,
                                 {"$select": "Id,Name,ContentDate,ContentLength,GeoFootprint,Online"})
    assert raw["title"].endswith("-RAW") and raw["title"][:-4] + ".SAFE" == cds["Name"]
    original = grd["title"].removesuffix("-GRD_HD")
    assert PARENT.fullmatch(original)
    scene = polygon(grd)
    official_raw = shape(cds["GeoFootprint"]).buffer(0)
    nearby = None
    if available is not None:
        name, record = available
        test = Polygon(record["points"][0]).buffer(0)
        a, b = nearest_points(scene, test)
        dlat = radians(b.y - a.y)
        dlon = radians(b.x - a.x)
        hav = sin(dlat / 2) ** 2 + cos(radians(a.y)) * cos(radians(b.y)) * sin(dlon / 2) ** 2
        nearby = {"available_raw": name, "official_nominal_intersects": scene.intersects(test),
                  "approx_boundary_separation_km": 2 * 6371.009 * asin(sqrt(hav))}
    zip_url, = [item["href"] for item in raw["links"] if urlsplit(item.get("href", "")).hostname == "datapool.asf.alaska.edu"]
    pieces = cds["Name"].removesuffix(".SAFE").lower().split("_")
    zarr_suffix = "-".join(pieces[-5:-1]) + ".zarr/zarr.json"
    routes = {"asf": zip_url, "cdse": f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({cdse_id})/$zip"}
    routes.update({pol: RF + f"{pieces[0]}-iw-raw-s-{pol}-" + zarr_suffix for pol in ("vv", "vh")})
    results = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        probes = {key: pool.submit(get, url, 256, prefix=256) for key, url in routes.items()}
        for key, future in probes.items():
            body, receipt, dest = future.result()
            results[key] = receipt
            ref = urlsplit(dest)
            if key == "asf" and ref.scheme == "https" and ref.hostname == "sentinel1.asf.alaska.edu" and not ref.query and not ref.fragment:
                _, target, _ = get(dest, 256, prefix=256)
                results["asf_canonical"] = target
    return {"role": which, "GRD": original, "same_orbit_and_take": original.lower().split("_")[-3:-1] == pieces[-3:-1],
            "author_chip_count_in_grd_slice": counts[original], "GRD_metadata_receipt": grd_receipt,
            "RAW": raw["title"][:-4], "RAW_metadata_receipt": raw_receipt, "CDSE_metadata_receipt": cdse_receipt,
            "CDSE_RAW_UTC": cds["ContentDate"], "ASF_GRD_UTC": [grd["time_start"], grd["time_end"]],
            "fraction_of_GRD_nominal_polygon_shared_with_exact_RAW_in_lonlat_plane": scene.intersection(official_raw).area / scene.area,
            "nearest_anonymously_listed_raw_comparison": nearby,
            "bounded_public_delivery_requests": results}


def run(cache):
    j, receipts = get_json(HF, 2_500_000)
    paths = [x["rfilename"] for x in j["siblings"] if x["rfilename"].endswith(".npz")]
    assert all(PARENT.search(item) for item in paths)
    counts = Counter(PARENT.search(item)[0] for item in paths)
    unique_times = {parent: timestamp(parent.split("_")[4]) for parent in counts}
    names_body = (cache / "names.json").read_bytes()
    names = json.loads(names_body)
    raw_times = {n: timestamp(n.split("-")[5]) for n in names}
    assert len(names) == len(raw_times) == 145 and len(counts) == 194 and len(paths) == 18_342
    closest = {raw_key: min((abs((stamp - s).total_seconds()), p) for p, s in unique_times.items())
               for raw_key, stamp in raw_times.items()}
    best, (gap, nearest) = min(closest.items(), key=lambda row: row[1][0])
    aligned = {str(seconds): sum(g <= seconds for g, _ in closest.values()) for seconds in (4, 20, 180, 900)}
    assert gap == 346 and aligned["180"] == 0
    available_product = None
    for file in sorted(cache.glob("cmr[0-9]*.json")):
        body = file.read_bytes()
        meta = json.loads(body)
        for key, val in meta.items():
            if best.split("-")[5] == key.split("_")[5].lower() and key.endswith("_42EC"):
                available_product = (key, val)
                geometry_cache_receipt = {"cache_filename": file.name, "sha256": sha256(body).hexdigest()}
    assert available_product
    with ThreadPoolExecutor(max_workers=2) as pool:
        details = list(pool.map(lambda params: pair(*params, counts, available_product if params[0] == "nearest_in_time" else None), PICKS))
    assert details[0]["GRD"] == counts.most_common(1)[0][0] and details[1]["GRD"] == nearest
    return {"catalogue_receipt": receipts, "label_scope": "GRD patches selected by AIS; not a scene census",
            "chip_paths": len(paths), "distinct_grd_parents": len(counts),
            "grd_parent_start_utc_range": [min(unique_times.values()).isoformat()+"Z", max(unique_times.values()).isoformat()+"Z"],
            "RFInject_catalogue_count": len(names), "ordinary_RFInject_cache_receipt": {"names_sha256": sha256(names_body).hexdigest(), **geometry_cache_receipt},
            "RFInject_raw_starts_within_seconds_before_any_spatial_gate": aligned,
            "envelope_start_smallest_difference_seconds": gap, "pairs": details,
            "new_known_native_scoring_area_km2": 0, "score_status": "not_run"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_rf_catalogue_cache", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(run(args.ordinary_rf_catalogue_cache), indent=2) + "\n", encoding="utf-8")
