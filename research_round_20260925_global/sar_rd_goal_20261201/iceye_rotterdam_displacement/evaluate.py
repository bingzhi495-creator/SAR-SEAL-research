"""Bounded ICEYE SAR-video pilot using public hydrography and geographic holdout controls."""
import argparse
import importlib
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import urlopen
import warnings

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import GCPTransformer
from rasterio.windows import Window
from scipy import ndimage, signal
import shapely
from shapely.ops import transform

HERE = Path(__file__).resolve().parent
BANDS = (1, 7, 13, 19, 25)
WINDOW = Window(0, 8192, 3480, 2048)
WATER_QUERY = "https://api.pdok.nl/kadaster/brt-top10nl/ogc/v1/collections/waterdeel_vlak/items?" + urlencode({
    "f": "json", "limit": 100, "bbox": "4.125,51.940,4.187,51.968"
})
BBOX = (4.125, 51.940, 4.187, 51.968)
PITCH = np.array([0.238016 * 24, 1.435563 * 4])
PATCH = 4
SEARCH = 21
EDGE = PATCH + SEARCH
MAX_SEEDS = 20
COASTAL_BUFFER_M = 65.0
BAND_ORDER = np.arange(len(BANDS), dtype=float) - 2
PLACEBO = np.array([3, 0, 2, 4, 1])


def water_masks(gcps, rows, cols):
    with urlopen(WATER_QUERY, timeout=25) as response:
        data = response.read(2_000_001)
    collection = json.loads(data)
    if len(data) > 2_000_000 or any(link["rel"] == "next" for link in collection["links"]):
        raise RuntimeError("Hydrography response exceeded its bounded spatial request")
    grid_rows, grid_cols = np.meshgrid(rows, cols, indexing="ij")
    with GCPTransformer(gcps) as mapper:
        lon, lat = mapper.xy(grid_rows.ravel(), grid_cols.ravel(), offset="center")
    lon, lat = np.asarray(lon), np.asarray(lat)
    from pyproj import Transformer
    project = Transformer.from_crs(4326, 32631, always_xy=True).transform
    x, y = project(lon, lat)
    water = shapely.union_all([
        transform(project, shapely.make_valid(shapely.geometry.shape(feature["geometry"])))
        for feature in collection["features"]
    ])
    inset = shapely.contains_xy(water.buffer(-COASTAL_BUFFER_M), x, y)
    outset = shapely.contains_xy(water.buffer(COASTAL_BUFFER_M), x, y)
    minx, miny, maxx, maxy = BBOX
    inside = (lon > minx + 0.001) & (lon < maxx - 0.001) & (lat > miny + 0.001) & (lat < maxy - 0.001)
    return (inset & inside).reshape(grid_rows.shape), (~outset & inside).reshape(grid_rows.shape), len(data)


def select_seeds(center, mask):
    response = ndimage.gaussian_filter(center, 1) - ndimage.gaussian_filter(center, 6)
    peaks = mask & (response == ndimage.maximum_filter(response, size=11))
    peaks[:EDGE] = peaks[-EDGE:] = False
    peaks[:, :EDGE] = peaks[:, -EDGE:] = False
    coords = np.column_stack(np.nonzero(peaks))
    if not len(coords):
        return []
    strength = response[coords[:, 0], coords[:, 1]]
    return coords[np.argsort(-strength, kind="stable")[:MAX_SEEDS]]


def ncc(template, search):
    centered = template - template.mean()
    if np.linalg.norm(centered) < 1e-6:
        return None
    kernel = np.ones(template.shape)
    raw = signal.correlate(search, centered, mode="valid")
    local_sum = signal.correlate(search, kernel, mode="valid")
    local_squared = signal.correlate(search * search, kernel, mode="valid")
    variance = np.maximum(local_squared - local_sum**2 / template.size, 1e-8)
    score = raw / (np.linalg.norm(centered) * np.sqrt(variance))
    index = np.unravel_index(np.argmax(score), score.shape)
    best = float(score[index])
    other = score.copy()
    y, x = index
    other[max(0, y-2):y+3, max(0, x-2):x+3] = -np.inf
    return np.asarray(index), best, best - np.max(other)


def tracks(images, seeds):
    accepted = []
    for row, col in seeds:
        template = images[2, row-PATCH:row+PATCH+1, col-PATCH:col+PATCH+1]
        steps = []
        for index, frame in enumerate(images):
            if index == 2:
                steps.append(np.zeros(2))
                continue
            result = ncc(template, frame[row-EDGE:row+EDGE+1, col-EDGE:col+EDGE+1])
            if result is None:
                break
            offset, best, margin = result
            if best < 0.35 or margin < 0.035 or np.any((offset == 0) | (offset == 2 * SEARCH)):
                break
            steps.append((offset - SEARCH) * PITCH)
        if len(steps) == len(BANDS):
            accepted.append(steps)
    return np.asarray(accepted, dtype=float).reshape((-1, len(BANDS), 2))


def fit_metrics(positions, order):
    pos = positions[:, order]
    slopes = np.sum(pos * BAND_ORDER[None, :, None], axis=1) / (BAND_ORDER @ BAND_ORDER)
    predicted = pos.mean(axis=1, keepdims=True) + slopes[:, None] * BAND_ORDER[None, :, None]
    rms = np.sqrt(np.mean(np.sum((pos - predicted)**2, axis=-1), axis=-1))
    modeled_extent = np.linalg.norm(slopes, axis=-1) * (len(BANDS) - 1)
    return rms, modeled_extent


def describe(positions):
    if not len(positions):
        return {"accepted_tracks": 0}
    rms, extent = fit_metrics(positions, np.arange(len(BANDS)))
    placebo_rms, placebo_extent = fit_metrics(positions, PLACEBO)
    return {
        "accepted_tracks": len(positions),
        "end_to_end_quantiles_m": np.round(np.percentile(np.linalg.norm(positions[:, -1] - positions[:, 0], axis=-1), [25, 50, 75, 100]), 3).tolist(),
        "median_linear_residual_m": round(float(np.median(rms)), 3),
        "ordered_ge_30m_extent_and_le_12m_residual": int(np.sum((extent >= 30) & (rms <= 12))),
        "permuted_ge_30m_extent_and_le_12m_residual": int(np.sum((placebo_extent >= 30) & (placebo_rms <= 12))),
    }


def evaluate(data):
    source = data["open_iceye_long_dwell"]["Rotterdam"]["assets"]["vid-cog"]["url"]
    sys.path.insert(0, str(HERE.parent / "long_beach_may02_motion"))
    proxy = importlib.import_module("focused_compare")
    sys.modules["sample"].SOURCE_HOSTS += ("iceye-open-data-catalog.s3.amazonaws.com",)
    proxy.CAP = 35 << 20
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
    with proxy.geotiff_ranges(source) as (url, archive):
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MULTIRANGE="SERIAL"):
            with rasterio.open("/vsicurl/" + url) as dataset:
                gcps, crs = dataset.gcps
                if not gcps or crs.to_epsg() != 4326 or 4 not in dataset.overviews(1):
                    raise ValueError("Missing native overview or embedded geographic mapping")
                raw = dataset.read(BANDS, window=WINDOW, out_shape=(len(BANDS), 512, 870), resampling=Resampling.nearest)
        receipt = {"bytes_read": archive.total_read, "file_bytes": archive.size, "etag": archive.etag}
    # Ground sample dimensions differ by axis. Aggregate six consecutive range bins on the 4x grid.
    raw = raw[:, :510, :].reshape((len(BANDS), 85, 6, 870)).mean(axis=2)
    images = np.log1p(raw)
    images = images - ndimage.gaussian_filter(images, (0, 7, 7))
    rows = WINDOW.row_off + 24 * np.arange(raw.shape[1]) + 11.5
    cols = WINDOW.col_off + 4 * np.arange(raw.shape[2]) + 1.5
    water, dry, vector_bytes = water_masks(gcps, rows, cols)
    support = ndimage.minimum_filter(raw.min(axis=0) > 0, size=2 * EDGE + 1)
    fit = dry & support
    holdout = fit.copy()
    fit[:, fit.shape[1] // 2:] = False
    holdout[:, :holdout.shape[1] // 2] = False
    sets = [select_seeds(images[2], zone) for zone in (fit, holdout, water & support)]
    groups = [tracks(images, chosen) for chosen in sets]
    # The initial half-window partition has no fitting support on this strip.
    # Choose a new land-only split using valid chart pixels, without any track scores.
    midpoint = int(np.median(np.nonzero(dry & support)[1]))
    partition = np.arange(raw.shape[2])
    inner_dry = dry & support
    extra_sets = [
        select_seeds(images[2], inner_dry & (partition < midpoint - 5)),
        select_seeds(images[2], inner_dry & (partition > midpoint + 5)),
    ]
    extra_fit, extra_holdout = [tracks(images, selected) for selected in extra_sets]
    registration = np.median(extra_fit, axis=0) if len(extra_fit) >= 3 else None
    aligned = None
    if registration is not None:
        aligned = {
            "fit_land": describe(extra_fit - registration),
            "holdout_land": describe(extra_holdout - registration),
            "water": describe(groups[2] - registration),
            "fit_translation_by_band_m": np.round(registration, 3).tolist(),
        }
    return {
        "source": source, "receipt": receipt, "hydrography": WATER_QUERY,
        "hydrography_bytes": vector_bytes, "hydrography_current_not_epoch": True,
        "embedded_gcps_count": len(gcps), "window_col_row_width_height": list(WINDOW.flatten()),
        "selected_bands_1_based": BANDS, "effective_pixel_spacing_m_range_azimuth": PITCH.tolist(),
        "coast_buffer_m": COASTAL_BUFFER_M, "scored_seed_counts": dict(zip(("fit_land", "holdout_land", "water"), map(len, sets))),
        "raw": dict(zip(("fit_land", "holdout_land", "water"), map(describe, groups))),
        "geometry_only_land_split_column_in_reduced_grid": midpoint,
        "geometry_only_split_land_seed_counts": list(map(len, extra_sets)),
        "geometry_only_split_land_raw": [describe(extra_fit), describe(extra_holdout)],
        "registered": aligned, "status": "pilot_without_verified_vessel_truth_or_radar_frame_utc",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "result.json")
    args = parser.parse_args()
    data = json.loads((HERE.parent / "independent_look_availability" / "availability.json").read_text(encoding="utf-8"))
    result = evaluate(data)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
