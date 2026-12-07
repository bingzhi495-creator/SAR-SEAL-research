"""Read two exact GRD tiles around the independently timed Ballard lock site."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import numpy as np
import requests
from scipy.interpolate import griddata
import tifffile


GRD = "S1C_IW_GRDH_1SDV_20261130T020114_20261130T020139_010560_0151E2_205D"
STAC = "https://earth-search.aws.element84.com/v1/search"
SB = "https://www.sciencebase.gov/catalog/item/69961ad3b66b01c0fd9b32c4?format=json"
POINT = (-122.397640, 47.665718)


def read(url, cap, *, params=None, span=None):
    with requests.Session() as client:
        client.auth = lambda request: request
        headers = {"Accept-Encoding": "identity"}
        if span:
            headers["Range"] = f"bytes={span[0]}-{span[1]}"
        with client.get(url, params=params, headers=headers, stream=True, timeout=(7, 20), allow_redirects=False) as response:
            body = response.raw.read(cap + 1, decode_content=True)
            if response.status_code != (206 if span else 200) or len(body) > cap:
                raise RuntimeError(f"HTTP {response.status_code}, bytes {len(body)}, {url}")
            return body, {"url": response.url, "bytes": len(body), "status": response.status_code,
                          "content_range": response.headers.get("Content-Range"), "sha256": sha256(body).hexdigest()}


def asset_urls():
    body, receipt = read(STAC, 60_000, params={
        "collections": "sentinel-1-grd", "bbox": "-122.408,47.660,-122.386,47.671",
        "datetime": "2026-11-30T02:00:50Z/2026-11-30T02:02:10Z", "limit": 20,
    })
    row, = json.loads(body)["features"]
    if GRD.rsplit("_", 1)[0] != row["id"]:
        raise ValueError("Unexpected matched GRD time or datatake")
    result = {}
    for pol in ("vv", "vh"):
        parsed = urlsplit(row["assets"][pol]["href"])
        if parsed.netloc != "sentinel-s1-l1c" or f"/{GRD}/" not in parsed.path:
            raise ValueError("Unexpected asset or open-data provider")
        result[pol] = "https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com" + parsed.path
    return result, receipt


def decode_tile(url):
    head, head_receipt = read(url, 65_536, span=(0, 65_535))
    with tifffile.TiffFile(BytesIO(head)) as tif:
        sheet = tif.pages[0]
        ties = np.array(sheet.tags[33922].value).reshape(-1, 6)
        guess = griddata(ties[:, 3:5], ties[:, :2], np.array([POINT]), method="linear")[0]
        col, row = (int(round(x)) for x in guess)
        block_rows, block_columns = sheet.tilelength, sheet.tilewidth
        across = (sheet.imagewidth + block_columns - 1) // block_columns
        tile_number = (row // block_rows) * across + col // block_columns
        offset, count = sheet.dataoffsets[tile_number], sheet.databytecounts[tile_number]
        if not 1 <= count <= 4_000_000:
            raise ValueError("The compressed local tile is outside this study's read limit")
        payload, tile_receipt = read(url, count, span=(offset, offset + count - 1))
        tile, _, _ = sheet.decode(payload, tile_number)
        data = tile[0, :, :, 0]
        r, c = row % block_rows, col % block_columns
        core = data[r - 12:r + 13, c - 12:c + 13]
        if core.shape != (25, 25) or not np.isfinite(core).all():
            raise ValueError("Lock-local tile missed the fixed complete read window")
        return {
            "header": head_receipt, "local_compressed_tile": tile_receipt, "full_GRD_dimensions": list(sheet.shape),
            "tile_index": tile_number, "tile_decoded_dimensions": list(data.shape), "embedded_geo_tie_points": len(ties),
            "predicted_column_row": [col, row], "fixed_local_window_shape": list(core.shape),
            "local_nonzero_amplitude_count": int(np.count_nonzero(core)), "local_median_uncalibrated_DN": float(median(core.ravel().tolist())),
            "local_max_uncalibrated_DN": int(core.max()), "local_array_sha256": sha256(core.astype("<u2").tobytes()).hexdigest(),
        }


def physical_model():
    source, sciencebase = read(SB, 45_000)
    metadata = json.loads(source)
    info, = [item for item in metadata["files"] if item["name"].startswith("README_")]
    attachment, source_receipt = read(info["url"], 10_000)
    module_txt = attachment.decode("utf-8-sig", errors="replace").lower()
    return {
        "sciencebase": sciencebase, "model_readme": source_receipt,
        "model_readme_mentions_lake_washington_ship_canal": "lake washington ship canal" in module_txt,
        "model_readme_mentions_ballard_locks": "ballard locks" in module_txt,
        "no_published_chamber_id_in_current_join": True,
        "site_dimensions_official_small_and_large_ft": [[150, 30], [825, 80]],
        "dimension_rectangles_approx_m2": [round(length * width * 0.3048**2, 1) for length, width in ((150, 30), (825, 80))],
    }


def run():
    urls, stac = asset_urls()
    safe_url = urls["vv"].split("measurement/", 1)[0] + "manifest.safe"
    safe, source = read(safe_url, 70_000)
    tree = ET.fromstring(safe)
    times = {key: [node.text for node in tree.findall(".//{*}" + key)] for key in ("startTime", "stopTime")}
    with ThreadPoolExecutor(max_workers=3) as executor:
        reads = {pol: executor.submit(decode_tile, asset) for pol, asset in urls.items()}
        geometry = executor.submit(physical_model)
        windows = {pol: job.result() for pol, job in reads.items()}
        scope = geometry.result()
    return {
        "same_datatake_GRD": GRD, "stac": stac, "production_manifest": source, "manifest_timestamps": times,
        "public_lock_reference_geometry": scope, "focused_grd_tiles": windows,
        "GRD_pixels_are_natively_detected_amplitude": True, "local_reference_pixel_uses_tie_point_interpolation": True,
        "exact_lock_chamber_scatterer_verified": False, "scientific_Level0_retrieved": False,
        "vessel_labels_admitted": 0, "formal_scored_area_km2": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.receipt.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
