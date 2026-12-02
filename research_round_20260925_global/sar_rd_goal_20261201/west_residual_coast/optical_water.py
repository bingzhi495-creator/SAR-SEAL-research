"""Sample Landsat-only annual water observations from bounded COG byte ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from threading import Lock

import numpy as np
import requests
import tifffile


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / p) for p in ("west_facility_conditional", "west_dated_fixed_catalog")]
from catalog import DAYS, EARLY, SCENE_FILES, ZONES, chart_corners, july_origin, ordinary
from catalog import previous_late_origin, range_column, read, read_calls, recover_grid
from catalog_audit import ASF


STAC = "https://explorer.digitalearth.africa/stac/search"
COLLECTION = "wofs_ls_summary_annual"
DOCS = "https://docs.digitalearthafrica.org/en/latest/data_specs/Landsat_WOfS_specs.html"
S3 = "s3://deafrica-services/"
HTTPS = "https://deafrica-services.s3.af-south-1.amazonaws.com/"
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
MISSING = -999
YEAR = 2020
PIXEL = 30
HEADER = 32 * 1024
DEFAULT_BUDGET = 48 * 1024 ** 2
NAMES = ("center", "east", "west", "north", "south")
STENCIL = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)])  # Optical native x/y lattice.
BANDS = ("count_wet", "count_clear")


@dataclass
class Transfer:
    limit: int
    requested: int = 0
    observed: int = 0
    n_ranges: int = 0
    mutex: Lock = field(default_factory=Lock)

    def fetch(self, url, start, length, etag=None):
        end = start + length - 1
        mime = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        if etag is not None:
            mime["If-Match"] = etag
        with self.mutex:
            if length < 1 or self.requested + length > self.limit:
                raise ValueError("The bounded optical transfer budget would be exceeded")
            self.requested += length
        with requests.get(url, params={"byte_range": f"{start}-{end}"}, headers=mime,
                          stream=True, timeout=(12, 28)) as response:
            advertised = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if response.status_code != 206 or advertised is None:
                raise ValueError(f"Expected bounded TIFF range, got HTTP {response.status_code}")
            lo, hi, size = map(int, advertised.groups())
            current_tag = response.headers.get("ETag")
            if (lo, hi) != (start, end) or hi >= size or (etag and etag != current_tag):
                raise ValueError("Unexpected asset version or response byte range")
            payload = response.raw.read(length + 1)
            if len(payload) != length:
                raise ValueError("Truncated or oversized TIFF byte-range response")
        with self.mutex:
            self.n_ranges += 1
            self.observed += len(payload)
        return payload, current_tag, size


def product_map(project):
    filenames = {day: SCENE_FILES[day] if day in EARLY else f"later_acquisitions/{day}/reference.json"
                 for day in DAYS}
    return {day: read(project / relative)["product"] for day, relative in filenames.items()}


def metadata_json(url, params):
    r = requests.get(url, params=params, timeout=(12, 25))
    r.raise_for_status()
    return r.json()


def envelope(product):
    results = metadata_json(ASF, {"granule_list": product, "output": "geojson"})
    from shapely.geometry import shape
    matches = [shape(f["geometry"]).bounds for f in results["features"]
               if f["properties"]["fileID"] == product + "-SLC"]
    (bounds,) = matches
    return bounds


def stac_annual(bounds):
    result = metadata_json(STAC, {"collections": COLLECTION, "limit": 100,
                                  "bbox": ",".join(map(str, bounds)),
                                  "datetime": f"{YEAR}-01-01/{YEAR}-12-31"})
    if any(link["rel"] == "next" for link in result["links"]):
        raise ValueError("Annual STAC query needs pagination before coverage can be established")
    return result["features"]


def ground_lattice(data, project, day, product, transformer):
    calls = read_calls(data, day)
    if day in EARLY:
        epsg = 32600 + ZONES[day]
        inv = transformer.from_crs(epsg, 4326, always_xy=True).transform
        params = (None, None, chart_corners, range_column, None, recover_grid)
        origin = july_origin(data, project, day, product, inv, params)
    else:
        epsg = 32631
        origin = previous_late_origin(data, day, calls["full"])
    transform = transformer.from_crs(epsg, 6933, always_xy=True)
    output = {}
    for scope, points in calls.items():
        xy = origin + 20. * (points[:, [2, 1]] + .5) * [1., -1.]
        optical_xy = np.column_stack(transform.transform(*xy.T))
        center = np.floor(optical_xy / PIXEL).astype(np.int64)
        output[scope] = center[:, None, :] + STENCIL
    return calls, output


def item_segments(items, targets):
    remaining = np.ones(len(targets), bool)
    for item in sorted(items, key=lambda value: value["id"]):
        properties = item["properties"]
        _, _, left, _, _, top = properties["proj:transform"][:6]
        sx, b, _, d, sy, _ = properties["proj:transform"][:6]
        if properties["proj:epsg"] != 6933 or (sx, sy, b, d) != (PIXEL, -PIXEL, 0, 0):
            raise ValueError("Unexpected STAC CRS or optical sampling grid")
        height, width = properties["proj:shape"]
        tile_origin = np.array([left, top]) / PIXEL
        if not np.array_equal(tile_origin, tile_origin.astype(int)):
            raise ValueError("Unexpected WOfS integer lattice")
        col = targets[:, 0] - int(tile_origin[0])
        row = int(tile_origin[1]) - targets[:, 1] - 1
        inside = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        if np.any(inside & ~remaining):
            raise ValueError("Optical archive contains overlapping annual pixel tile ownership")
        if inside.any():
            remaining[inside] = False
            yield item, np.flatnonzero(inside), row[inside], col[inside]


def read_asset(transfer, item, band, row, col):
    asset = item["assets"][band]
    href = asset["href"]
    if not href.startswith(S3):
        raise ValueError("Expected the anonymous official DE Africa bucket")
    url = HTTPS + href.removeprefix(S3)
    initial, etag, size = transfer.fetch(url, 0, HEADER)
    if not etag:
        raise ValueError("The annual optical asset did not provide an ETag")
    out = np.full(len(row), MISSING, dtype=np.int16)
    with tifffile.TiffFile(BytesIO(initial)) as tiff:
        page = tiff.pages[0]
        _, _, x_left, _, _, y_top = asset["proj:transform"][:6]
        if (page.shape != tuple(asset["proj:shape"]) or page.dtype != np.dtype("i2")
                or not page.is_tiled or page.geotiff_tags["ProjectedCSTypeGeoKey"] != 6933
                or page.tags["ModelTiepointTag"].value[3:5] != (x_left, y_top)
                or page.tags["ModelPixelScaleTag"].value[:2] != (PIXEL, PIXEL)
                or int(page.tags["GDAL_NODATA"].value) != MISSING):
            raise ValueError("Native TIFF geometry or quality metadata disagree with STAC")
        n_columns = (page.imagewidth + page.tilewidth - 1) // page.tilewidth
        tile = row // page.tilelength * n_columns + col // page.tilewidth
        for index in np.unique(tile):
            at = np.flatnonzero(tile == index)
            offset, count = page.dataoffsets[index], page.databytecounts[index]
            if not count:
                continue
            if offset + count <= len(initial):
                chunk = initial[offset:offset + count]
            else:
                chunk, _, seen_size = transfer.fetch(url, offset, count, etag=etag)
                if seen_size != size:
                    raise ValueError("COG size changed during data-block access")
            decoded, position, _ = page.decode(chunk, int(index))
            if decoded is None:
                continue
            r0, c0 = position[2:4]
            out[at] = decoded[0, row[at] - r0, col[at] - c0, 0]
    return out, {"url": url, "etag": etag, "bytes_in_source": size,
                 "native_blocks_needed": int(len(np.unique(tile)))}


def annual_samples(stac_items, target_cells, transfer):
    values = {name: np.full(len(target_cells), MISSING, dtype=np.int16) for name in BANDS}
    assets = []
    with ThreadPoolExecutor(8) as workers:
        pending = [
            (item["id"], idx, band, workers.submit(read_asset, transfer, item, band, row, col))
            for item, idx, row, col in item_segments(stac_items, target_cells)
            for band in BANDS
        ]
        for item, idx, band, task in pending:
            raw, receipt = task.result()
            values[band][idx] = raw
            assets.append({"STAC_item": item, "band": band, **receipt})
    wet, clear = (values[name] for name in BANDS)
    known = (wet != MISSING) & (clear != MISSING)
    if not np.array_equal(wet != MISSING, clear != MISSING) or np.any(
            (wet[known] < 0) | (clear[known] < wet[known])):
        raise ValueError("Invalid paired Landsat wet/clear counts")
    frequency = np.divide(wet, clear, where=known & (clear > 0),
                          out=np.full(len(wet), np.nan, np.float32))
    return {"wet_count": wet, "clear_count": clear, "frequency": frequency}, assets


def save_day(folder, day, calls, indices, annual):
    bank = {}
    stats = {}
    for scope, call in calls.items():
        bank[scope + "_calls"] = call
        pick = indices[scope]
        for name, values in annual.items():
            bank[f"{scope}_annual_{name}"] = values[pick]
        clear = bank[f"{scope}_annual_clear_count"]
        wet = bank[f"{scope}_annual_frequency"]
        stats[scope] = {
            "aligned_rows": len(call),
            "center_has_any_clear_observation": int(np.sum(clear[:, 0] > 0)),
            "all_five_have_clear_observations": int(np.sum((clear > 0).all(axis=1))),
            "center_has_at_least_five_clear_observations": int(np.sum(clear[:, 0] >= 5)),
            "center_has_at_least_five_clear_and_at_most_005_water_fraction": int(
                np.sum((clear[:, 0] >= 5) & (wet[:, 0] <= .05))),
        }
    path = folder / f"{day}_optical.npz"
    pending = path.with_suffix(".part")
    with pending.open("xb") as stream:
        np.savez_compressed(stream, **bank)
    with np.load(ordinary(pending), allow_pickle=False) as verified:
        for key in bank:
            np.testing.assert_array_equal(verified[key], bank[key])
    if path.exists():
        ordinary(path)
    pending.replace(path)
    return stats


def run(data, project, limit):
    sys.path.insert(0, str(ordinary(project / "tools_local")))
    from pyproj import Transformer
    products = product_map(project)
    with ThreadPoolExecutor(len(DAYS)) as workers:
        bounds = dict(zip(DAYS, workers.map(envelope, products.values()), strict=True))
    europe, *africa = DAYS
    limits = np.asarray([bounds[day] for day in africa])
    broad = (*limits[:, :2].min(axis=0), *limits[:, 2:].max(axis=0))
    items = stac_annual(broad)
    europe_items = stac_annual(bounds[europe])
    if europe_items or not items:
        raise ValueError("Expected Africa annual STAC coverage, with July 19 outside the archive")
    calls, lattices = {}, {}
    for day, product in products.items():
        calls[day], lattices[day] = ground_lattice(data, project, day, product, Transformer)
    keys = [(day, scope) for day in africa for scope in calls[day]]
    targets, inverse = np.unique(np.concatenate([lattices[d][s].reshape(-1, 2) for d, s in keys]),
                                 axis=0, return_inverse=True)
    positions = {d: {} for d in DAYS}
    first = 0
    for d, s in keys:
        shape = lattices[d][s].shape[:2]
        limit_row = first + np.prod(shape)
        positions[d][s] = inverse[first:limit_row].reshape(shape)
        first = limit_row
    transfer = Transfer(limit)
    print("Annual STAC items", len(items), "unique requested optical cells", len(targets), flush=True)
    annual, used_assets = annual_samples(items, targets, transfer)
    missing = {"wet_count": np.array([MISSING], np.int16), "clear_count": np.array([MISSING], np.int16),
               "frequency": np.array([np.nan], np.float32)}
    positions[europe] = {s: np.zeros(coords.shape[:2], int) for s, coords in lattices[europe].items()}
    folder = data / HERE.name
    folder.mkdir(exist_ok=True)
    ordinary(folder)
    dates = {}
    for day in DAYS:
        stats = save_day(folder, day, calls[day], positions[day], missing if day == europe else annual)
        dates[day] = stats
        print(day, stats, flush=True)
    return {
        "source": "Digital Earth Africa Landsat Water Observations from Space Annual Summary",
        "product_documentation": DOCS, "catalog": STAC, "year": YEAR,
        "data_timing": "2020 annual clear Landsat observations, including dates after the radar acquisitions",
        "interpretation": "Persistent optical water/land evidence only. Zero clear is unobserved. "
                          "A shore or water class alone establishes no vessel identity.",
        "stationary_water_reference_is_retrospective": True,
        "late_object_references_read": False,
        "July19_annual_STAC_items": len(europe_items),
        "native_grid": {"epsg": 6933, "spacing_m": PIXEL, "stencil": NAMES},
        "bytes_received": transfer.observed,
        "network_range_requests": transfer.n_ranges,
        "maximum_raster_transfer_bytes": transfer.limit,
        "unique_sampled_native_cells": len(targets),
        "used_assets": used_assets,
        "source_frequency": "count_wet / count_clear for strictly positive clear counts",
        "by_date": dates,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--limit-mib", type=int, default=DEFAULT_BUDGET // 1024 ** 2)
    args = parser.parse_args()
    summary = run(args.data.absolute(), args.project.absolute(), args.limit_mib * 1024 ** 2)
    (HERE / "optical_water.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
