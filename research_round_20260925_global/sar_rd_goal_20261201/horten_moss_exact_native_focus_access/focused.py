"""Verify official archive lineage and read four bounded Level-1 GRD intensity crops."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import numpy as np
import requests
from scipy.interpolate import griddata
import tifffile

from native import HERE, PRODUCTS, ROOT, SPAN


GRD = {
    "015480": ("S1C_IW_GRDH_1SDV_20261205T170129_20261205T170154_010642_015480_BF06", "A8BD"),
    "00B231": ("S1D_IW_GRDH_1SDV_20261206T165347_20261206T165412_005787_00B231_FC59", "0C85"),
}
SLC_SUFFIXES = {"4283", "24FB", "E59D"}
SLC_CONCEPTS = ("G4441008447-ASF", "G4441008527-ASF", "G4442601200-ASF", "G4442601345-ASF")
RF = "https://huggingface.co/api/buckets/ESA-philab/RFInject-v1-L0/tree"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
STAC = "https://earth-search.aws.element84.com/v1/search"
# Fixed middle of the public bearing between the two ferry terminals. No vessel position is used.
REFERENCE = (10.571, 59.421)


def read(url, cap, params=None, span=None, require=None):
    headers = {"Accept-Encoding": "identity"}
    if span:
        headers["Range"] = span
    with requests.get(url, params=params, timeout=(8, 23), stream=True, auth=lambda q: q, headers=headers) as reply:
        actual = reply.raw.read(cap + (require is not None), decode_content=True)
        if require is not None and (reply.status_code != require or len(actual) > cap):
            raise RuntimeError(f"Unexpected status or byte cap at {url}")
        if span and re.match(r"bytes=\d+-\d+", span) and require == 206:
            match = re.match(r"bytes=([0-9]+)-([0-9]+)", span)
            first, last = map(int, match.groups())
            got = reply.headers.get("Content-Range") or ""
            if not got.startswith(f"bytes {first}-{last}/") or len(actual) != last - first + 1:
                raise ValueError("HTTP partial read was not the exact requested byte range")
        info = {"url": url, "http": reply.status_code, "bytes": len(actual),
                "range": reply.headers.get("Content-Range"), "sha256": sha256(actual).hexdigest(),
                "pagination": reply.headers.get("Link"), "cmr_hits": reply.headers.get("CMR-Hits")}
    return actual, info


def prefix(url):
    try:
        body, status = read(url, 32, span="bytes=0-31")
    except requests.RequestException as exc:
        return {"url": url, "http": None, "bytes": 0, "range": None, "attempt_error": type(exc).__name__,
                "has_archive_signature": False, "has_tiff_signature": False}
    return status | {"has_archive_signature": body.startswith(b"PK\x03\x04"),
                     "has_tiff_signature": body[:4] in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+")}


def bucket():
    body, meta = read(RF, 55_000, params={"limit": 1000, "recursive": "false", "sort": "path"}, require=200)
    contents = json.loads(body)
    if meta["pagination"]:
        raise ValueError("Unexpected live RFInject pagination")
    zarrs = [x["path"] for x in contents if x["path"].endswith(".zarr")]
    return meta | {"total_entries": len(contents), "zarr_entries": len(zarrs),
                   "same_dated_orbit_take_entries": [name for name in zarrs if any(
                       take in name and "2026120" in name for take in ("015480", "00b231"))]}


def native_asf(name):
    body, meta = read(CMR, 15_000, params={"provider": "ASF", "granule_ur": name + "*", "options[granule_ur][pattern]": "true",
                                           "page_size": 8}, require=200)
    items = json.loads(body)["items"]
    science, = [x["umm"] for x in items if x["umm"]["GranuleUR"] == name + "-RAW"]
    download, = [url["URL"] for url in science["RelatedUrls"] if url["URL"].startswith("https://datapool.asf.alaska.edu/RAW/")]
    return {"product": name, "metadata": meta, "native_download": prefix(download)}


def burst_asf(concept):
    body, meta = read(f"https://cmr.earthdata.nasa.gov/search/concepts/{concept}.umm_json", 8000, require=200)
    source = json.loads(body)
    tiff, = [link["URL"] for link in source["RelatedUrls"] if link["URL"].endswith(".tiff")]
    return {"concept": concept, "metadata": meta, "name": source["GranuleUR"], "focused_science": prefix(tiff)}


def nbs_catalog(path):
    body, meta = read(f"{ROOT}catalog/nbsArchive/{path}/catalog.xml", 200_000, require=200)
    active = set(PRODUCTS) | SLC_SUFFIXES
    rows = [entry.get("urlPath") for entry in ET.fromstring(body).iter() if entry.get("urlPath")]
    selection = [row for row in rows if row.rsplit("_", 1)[-1].removesuffix(".zip") in active
                 and any(f"_{take}_" in row for take in GRD)]
    return {"catalog": meta, "objects_by_product": dict(Counter(row.split('/')[-1].split('_')[2] for row in rows)),
            "exact_assets": [prefix(f"{ROOT}fileServer/{member}") for member in selection]}


def grd_crop(url):
    head, receipt = read(url, 65_536, span="bytes=0-65535", require=206)
    size = 17
    half = size // 2
    with tifffile.TiffFile(BytesIO(head)) as tif:
        raster = tif.pages[0]
        tie = np.asarray(raster.tags[33922].value).reshape(-1, 6)
        column, line = (int(round(value)) for value in griddata(tie[:, 3:5], tie[:, :2], [REFERENCE], method="linear")[0])
        if not 0 <= column - half <= column + half < raster.imagewidth or not 0 <= line - half <= line + half < raster.imagelength:
            raise ValueError("Fixed crop lies outside the focused raster")
        across = (raster.imagewidth + raster.tilewidth - 1) // raster.tilewidth
        sorted_tiles = sorted({((line + i) // raster.tilelength) * across + (column + j) // raster.tilewidth
                               for i in range(-half, half + 1) for j in range(-half, half + 1)})
        tiles = {}
        tile_receipts = []
        for tile in sorted_tiles:
            start, count = raster.dataoffsets[tile], raster.databytecounts[tile]
            if not 1 <= count <= 1_500_000:
                raise ValueError("Tile exceeds compressed read cap")
            payload, meta = read(url, count, span=f"bytes={start}-{start + count - 1}", require=206)
            decoded, _, _ = raster.decode(payload, tile)
            tiles[tile] = decoded[0, :, :, 0]
            tile_receipts.append(meta)
        crop = np.empty((size, size), dtype=np.uint16)
        for i, row in enumerate(range(line - half, line + half + 1)):
            for j, col in enumerate(range(column - half, column + half + 1)):
                tile = (row // raster.tilelength) * across + col // raster.tilewidth
                crop[i, j] = tiles[tile][row % raster.tilelength, col % raster.tilewidth]
    return {"header": receipt, "tiles": tile_receipts, "tiepoint_count": len(tie), "shape": list(crop.shape),
            "valid_nonzero_DN": int(np.count_nonzero(crop)), "median_uncalibrated_DN": float(np.median(crop)),
            "maximum_uncalibrated_DN": int(np.max(crop)), "crop_sha256": sha256(crop.astype('<u2').tobytes()).hexdigest()}


def grd_scene(item):
    take = item["id"].split("_")[-1]
    name, suffix = GRD[take]
    if item["id"] != name.rsplit("_", 1)[0]:
        raise ValueError("Unexpected same-datatake GRD acquisition")
    urls = {}
    for pol in ("vv", "vh"):
        asset = urlsplit(item["assets"][pol]["href"])
        if asset.netloc != "sentinel-s1-l1c" or f"/{name}/" not in asset.path:
            raise ValueError("Unexpected GRD product path")
        urls[pol] = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com" + asset.path
    manifest = urls["vv"].split("measurement/", 1)[0] + "manifest.safe"
    body, meta = read(manifest, 80_000, require=200)
    tree = ET.fromstring(body)
    start, stop = [SPAN["utc"](tree.find(f".//{{*}}{key}").text.rstrip("Z") + "Z") for key in ("startTime", "stopTime")]
    burst_start, burst_stop = [SPAN["utc"](x) for x in PRODUCTS[suffix][2:4]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pol: pool.submit(grd_crop, asset) for pol, asset in urls.items()}
    return {"grd_product": name, "manifest": meta, "manifest_clock": [start.isoformat(), stop.isoformat()],
            "manifest_overlap_seconds_with_selected_SLC_burst": max(0, (min(stop, burst_stop) - max(start, burst_start)).total_seconds()),
            "grd_channel_crops": {pol: job.result() for pol, job in jobs.items()}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "focused_receipt.json")
    opts = parser.parse_args()
    data, catalog = read(STAC, 45_000, params={"bbox": "10.47,59.40,10.67,59.44", "collections": "sentinel-1-grd",
                          "datetime": "2026-12-05T17:00:00Z/2026-12-06T16:55:00Z", "limit": 20}, require=200)
    raw = json.loads(data)
    items = [x for x in raw["features"] if x["id"].split("_")[-1] in GRD]
    if len(items) != 2 or raw["numberReturned"] != raw["numberMatched"]:
        raise ValueError("Unexpected Earth Search returned cohort size")
    with ThreadPoolExecutor(max_workers=8) as pool:
        scenes = [pool.submit(grd_scene, item) for item in items]
        rfb = pool.submit(bucket)
        asf = [pool.submit(native_asf, record[1]) for record in PRODUCTS.values()]
        slc = [pool.submit(burst_asf, id_) for id_ in SLC_CONCEPTS]
        nbs = [pool.submit(nbs_catalog, path) for path in sorted({value[0] for value in PRODUCTS.values()})]
    result = {"rfinject_live_bucket": rfb.result(), "asf_exact_native": [x.result() for x in asf],
              "asf_exact_focused_bursts": [x.result() for x in slc], "nbs_catalog": [x.result() for x in nbs],
              "earth_search_focused": catalog, "grd": [x.result() for x in scenes],
              "native_scoring_area_km2": 0, "vessel_identity_assigned_from_crops": 0}
    opts.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
