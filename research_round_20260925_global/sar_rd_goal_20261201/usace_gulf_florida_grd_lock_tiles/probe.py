"""Decode all TIFF tiles intersecting three preselected lock-local GRD windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
from urllib.parse import urlsplit

import numpy as np
from scipy.interpolate import griddata
import tifffile


BASE = Path(__file__).resolve().parent
COMMON = runpy.run_path(str(BASE.parent / "ballard_lock_coincident_grd_tiles" / "probe.py"))
STAC = "https://earth-search.aws.element84.com/v1/collections/sentinel-1-grd/items/"
SITES = {
    "F160": ("S1D_IW_GRDH_1SDV_20261114T000138_20261114T000203_005456_00A6B4", "F22A", (-90.026955, 29.965559)),
    "AC35": ("S1D_IW_GRDH_1SDV_20261126T000138_20261126T000203_005631_00ACD5", "B96C", (-89.972151, 29.915097)),
    "D3B4": ("S1D_IW_GRDH_1SDV_20261129T232814_20261129T232839_005689_00AED8", "213F", (-80.638968, 28.409165)),
}
RADIUS = 12


def measure(url, point):
    head, header = COMMON["read"](url, 65536, span=(0, 65535))
    windows = []
    with tifffile.TiffFile(BytesIO(head)) as tif:
        page = tif.pages[0]
        ties = np.array(page.tags[33922].value).reshape(-1, 6)
        center_x, center_y = map(lambda q: int(round(q)), griddata(ties[:, 3:5], ties[:, :2], np.array([point]), method="linear")[0])
        x0, y0, x1, y1 = center_x - RADIUS, center_y - RADIUS, center_x + RADIUS + 1, center_y + RADIUS + 1
        if not 0 <= x0 < x1 <= page.imagewidth or not 0 <= y0 < y1 <= page.imagelength:
            raise ValueError("Window projects outside the detected GRD raster")
        height, width = page.tilelength, page.tilewidth
        n_across = (page.imagewidth + width - 1) // width
        data = np.zeros((y1 - y0, x1 - x0), dtype="<u2")
        filled = np.zeros_like(data, dtype=bool)
        for ty in range(y0 // height, (y1 - 1) // height + 1):
            for tx in range(x0 // width, (x1 - 1) // width + 1):
                index = ty * n_across + tx
                offset, count = page.dataoffsets[index], page.databytecounts[index]
                if not 1 <= count <= 4_000_000:
                    raise ValueError("Unexpected scientific tile size")
                body, receipt = COMMON["read"](url, count, span=(offset, offset + count - 1))
                vals, _, _ = page.decode(body, index)
                bounds_x = max(x0, tx * width), min(x1, (tx + 1) * width)
                bounds_y = max(y0, ty * height), min(y1, (ty + 1) * height)
                dst_x, dst_y = slice(bounds_x[0] - x0, bounds_x[1] - x0), slice(bounds_y[0] - y0, bounds_y[1] - y0)
                src_x = slice(bounds_x[0] - tx * width, bounds_x[1] - tx * width)
                src_y = slice(bounds_y[0] - ty * height, bounds_y[1] - ty * height)
                data[dst_y, dst_x] = vals[0, src_y, src_x, 0]
                filled[dst_y, dst_x] = True
                windows.append({"tile_index": index, "samples_from_tile": (bounds_x[1] - bounds_x[0]) * (bounds_y[1] - bounds_y[0]), "receipt": receipt})
    if not np.all(filled):
        raise RuntimeError("Window is missing one or more requested pixels")
    return {
        "header": header, "decoded_tiles": windows, "sampled_pixel_columns_and_rows": [center_x, center_y],
        "size": list(data.shape), "nonzero_samples": int(np.count_nonzero(data)), "median_unscaled_DN": float(np.median(data)),
        "window_sha256_le_U16": sha256(data.tobytes()).hexdigest(),
    }


def read_site(key):
    item, unique_suffix, point = SITES[key]
    raw, metadata = COMMON["read"](STAC + item, 60_000)
    asset = json.loads(raw)
    result = {}
    for channel in ("VV", "VH"):
        path = urlsplit(asset["assets"][channel.lower()]["href"])
        if path.netloc != "sentinel-s1-l1c" or f"/{item}_{unique_suffix}/" not in path.path:
            raise ValueError("STAC asset does not match the reviewed product")
        result[channel] = measure("https://sentinel-s1-l1c.s3.eu-central-1.amazonaws.com" + path.path, point)
    return {"GRD": item + "_" + unique_suffix, "exact_UTC_catalogue_item_datetime": asset["properties"]["datetime"], "STAC": metadata, "channels": result}


def run():
    with ThreadPoolExecutor(max_workers=3) as executor:
        result = dict(zip(SITES, executor.map(read_site, SITES)))
    return {
        "sites": result, "local_cog_imagery_only": True, "processed_amplitude_without_phase": True,
        "lock_transit_record_verified_separately": True, "no_precise_individual_object_pixel_match": True,
        "new_native_RD_or_whole_scene_score": None, "source_pixels_persisted": False,
        "compressed_tile_bytes_total": sum(tile["receipt"]["bytes"] for site in result.values()
                                           for channel in site["channels"].values() for tile in channel["decoded_tiles"]),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    args = cli.parse_args()
    args.receipt.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
