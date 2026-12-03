"""Read matched spring 2020 VV coherence-family metrics on arbitrary UTM points."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import requests

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT.parent
sys.path.insert(0, str(PUBLIC / "west_repeat_pass_coherence"))
from probe import OFFSET_M, URL, center_xy, inverse_utm, read_calls, tile_labels

CORE_METRICS = ("COH12", "COH24", "COH36", "COH48")
MODEL_METRICS = ("rho", "tau")
CENTER = OFFSET_M[:1].copy()
MAX_TILE_BYTES = 4 << 20
TRANSFER_BUDGET_BYTES = 40 << 20
DEFAULT_WORKERS = 6
NATIVE_GRID_SIZE = 1200


def pixel_indexes(latlon):
    """Upper-left, integer-cell owner including exact tile border points."""
    query = np.asarray(latlon, dtype=np.float64).copy()
    latitude, longitude = query.T
    latitude[:] = np.where(
        latitude == np.floor(latitude), np.nextafter(latitude, -np.inf), latitude
    )
    north = np.floor(latitude) + 1
    west = np.floor(longitude)
    row = np.clip(
        np.floor((north - np.asarray(latlon)[:, 0]) * NATIVE_GRID_SIZE), 0, NATIVE_GRID_SIZE - 1
    ).astype(int)
    column = np.clip(
        np.floor((longitude - west) * NATIVE_GRID_SIZE), 0, NATIVE_GRID_SIZE - 1
    ).astype(int)
    return np.asarray(tile_labels(query)), row, column


def metric_url(tile, metric):
    if metric not in CORE_METRICS + MODEL_METRICS:
        raise ValueError(f"Unexpected coherence metric: {metric}")
    return f"{URL}/{tile}/{tile}_spring_vv_{metric}.tif"


def metadata(object_key):
    tile, metric = object_key
    url = metric_url(tile, metric)
    with requests.Session() as session:
        session.trust_env = False
        with session.head(url, timeout=(6, 14)) as response:
            if response.status_code == 404:
                return 404, 0
            response.raise_for_status()
            if response.status_code != 200:
                raise ValueError(f"Unexpected HEAD status for {url}")
            nbytes = int(response.headers["Content-Length"])
    if nbytes <= 0:
        raise ValueError(f"Unexpected empty coherence raster object: {url}")
    return 200, nbytes


def grid_from_tile(tile):
    north, west = int(tile[1:3]), int(tile[4:])
    return north if tile[0] == "N" else -north, west if tile[3] == "E" else -west


def read_pixels(tile, metric, rows, columns, expected_bytes):
    url = metric_url(tile, metric)
    with requests.Session() as session:
        session.trust_env = False
        with session.get(
            url, headers={"Accept-Encoding": "identity"}, stream=True, timeout=(8, 18)
        ) as response:
            response.raise_for_status()
            actual = int(response.headers["Content-Length"])
            if response.status_code != 200 or actual != expected_bytes:
                raise ValueError(f"Public object changed size after planning: {url}")
            raw = response.raw.read(expected_bytes)
    if len(raw) != expected_bytes:
        raise ValueError(f"Public object truncated during transfer: {url}")
    with Image.open(BytesIO(raw)) as image:
        matrix = np.asarray(image)
        scale = image.tag_v2.get(33550)
        tie = image.tag_v2.get(33922)
    north, west = grid_from_tile(tile)
    if matrix.shape != (NATIVE_GRID_SIZE, NATIVE_GRID_SIZE) or not np.issubdtype(
        matrix.dtype, np.integer
    ):
        raise ValueError(f"Unexpected coherence raster dimensions or sample type: {url}")
    if not np.allclose(scale[:2], [1 / NATIVE_GRID_SIZE] * 2) or tie[:5] != (
        0., 0., 0., west, north
    ):
        raise ValueError(f"Unexpected georeferencing in coherence raster: {url}")
    if metric in CORE_METRICS and (matrix.dtype != np.uint8 or matrix.max() > 100):
        raise ValueError(f"Invalid coherence encoding: {url}")
    if metric == "rho" and matrix.max() > 1000:
        raise ValueError(f"Invalid rho encoding: {url}")
    if metric in MODEL_METRICS and matrix.dtype.itemsize < 2:
        raise ValueError(f"Unexpected model encoding: {url}")
    actual = matrix[rows, columns]
    result = actual.astype(np.float32) / (100 if metric in CORE_METRICS else 1000)
    result[actual == 0] = np.nan
    return result


def _size(metrics, objects):
    return sum(nbytes for (_, metric), (_, nbytes) in objects.items() if metric in metrics)


def _coverage(values, metrics, required):
    valid = np.isfinite(values)
    required_indexes = [metrics.index(metric) for metric in required]
    at_center = valid[:, 0, required_indexes].all(axis=1)
    return {
        "points": len(values),
        "center_per_metric": dict(zip(metrics, valid[:, 0].sum(axis=0).tolist(), strict=True)),
        "all_offsets_per_metric": dict(zip(metrics, valid.all(axis=1).sum(axis=0).tolist(), strict=True)),
        "center_all_required": int(at_center.sum()),
        "all_offsets_all_required": int(valid[:, :, required_indexes].all(axis=(1, 2)).sum()),
        "center_all_selected": int(valid[:, 0].all(axis=1).sum()),
    }


def sample_points(
    groups,
    *,
    offsets=CENTER,
    metrics=CORE_METRICS,
    extra_metrics=(),
    budget_bytes=TRANSFER_BUDGET_BYTES,
    workers=DEFAULT_WORKERS,
):
    """Return drawn float32 arrays [points, offsets, metrics] and an aggregate receipt.

    Each group is an (N x 2 easting/northing array, WGS84 northern UTM zone int).
    The first offset is the unshifted center. Retrieval is memory-only. The
    optional metric family is admitted only in full under the preflight cap.
    """
    required, optional = tuple(metrics), tuple(extra_metrics)
    requested = required + optional
    offsets = np.asarray(offsets, dtype=np.float64)
    if (
        not groups or not required or len(set(requested)) != len(requested)
        or not set(requested) <= set(CORE_METRICS + MODEL_METRICS)
        or offsets.ndim != 2 or offsets.shape[1:] != (2,) or not len(offsets)
        or not np.all(np.isfinite(offsets)) or not np.all(offsets[0] == 0)
        or budget_bytes <= 0 or workers <= 0
    ):
        raise ValueError("Invalid groups, metrics, offsets or transfer limits")

    slices, tiles, rows, columns = {}, [], [], []
    edge = 0
    for group, (xy, zone) in groups.items():
        xy = np.asarray(xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all() or not 1 <= zone <= 60:
            raise ValueError(f"Unexpected northern UTM points for {group}")
        t, r, c = pixel_indexes(inverse_utm((xy[:, None] + offsets).reshape(-1, 2), zone))
        tiles.append(t)
        rows.append(r)
        columns.append(c)
        slices[group] = slice(edge, edge + len(t))
        edge += len(t)
    tiles, rows, columns = (np.concatenate(q) for q in (tiles, rows, columns))
    assigned = {tile: np.flatnonzero(tiles == tile) for tile in sorted(set(tiles))}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        keys = [(tile, metric) for tile in assigned for metric in requested]
        objects = dict(zip(keys, executor.map(metadata, keys), strict=True))
        required_bytes = _size(required, objects)
        if required_bytes > budget_bytes:
            raise ValueError(f"Required raster family needs {required_bytes} bytes, cap {budget_bytes}")
        oversized = {metric for (_, metric), (_, nbytes) in objects.items() if nbytes > MAX_TILE_BYTES}
        if oversized.intersection(required):
            raise ValueError("A required coherence raster exceeds the per-tile maximum")
        optional_admitted = not oversized and _size(requested, objects) <= budget_bytes
        selected = requested if optional_admitted else required
        fetches = {}
        for (tile, metric), (status, nbytes) in objects.items():
            if status != 200 or metric not in selected:
                continue
            slots = assigned[tile]
            task = executor.submit(read_pixels, tile, metric, rows[slots], columns[slots], nbytes)
            fetches[task] = slots, selected.index(metric)
        out = np.full((edge, len(selected)), np.nan, dtype=np.float32)
        for task, (slots, metric_index) in fetches.items():
            out[slots, metric_index] = task.result()

    output = {
        group: out[section].reshape(-1, len(offsets), len(selected))
        for group, section in slices.items()
    }
    receipt = {
        "metrics": list(selected),
        "required_metrics": list(required),
        "unread_due_to_budget": [metric for metric in optional if metric not in selected],
        "offsets_m": offsets.tolist(),
        "tiles_requested": len(assigned),
        "metadata_status_by_metric": {
            metric: dict(Counter(status for (_, kind), (status, _) in objects.items() if kind == metric))
            for metric in requested
        },
        "object_payload_bytes_by_metric": {metric: _size((metric,), objects) for metric in selected},
        "public_processed_bytes_in_memory": _size(selected, objects),
        "optional_complete_family_projected_bytes": _size(requested, objects),
        "budget_bytes": budget_bytes,
        "source_season": "2020-03 through 2020-05",
        "nodata": "Archive DN=0 or unavailable tile is NaN",
        "coverage": {key: _coverage(value, selected, required) for key, value in output.items()},
    }
    return output, receipt


def ordinary_points(data, project, cutoff):
    """Only public development candidate coordinates. Keeps every bank's order."""
    plans = {
        "july19_cal": ("20200719", "full"),
        "july24_cal": ("20200724", "full"),
        "july24_train": ("20200724", "train"),
        "august_full": ("20200824", "full"),
        "august_sub": ("20200824", "sub"),
        "september_full": ("20200910", "full"),
        "september_sub": ("20200910", "sub"),
    }
    result = {}
    for group, (day, scope) in plans.items():
        calls, zone, origin = read_calls(data, project, day, scope)
        locations = center_xy(calls[calls[:, 0] >= cutoff], origin)
        result[group] = (locations, zone)
    return result


def main():
    from probe import ORIGINAL_HIGH

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--cutoff", type=float, default=float(ORIGINAL_HIGH))
    parser.add_argument("--five-offsets", action="store_true")
    args = parser.parse_args()
    groups = ordinary_points(args.data, args.project, args.cutoff)
    _, receipt = sample_points(
        groups, offsets=OFFSET_M if args.five_offsets else CENTER, extra_metrics=MODEL_METRICS
    )
    receipt["original_rd_score_cutoff"] = args.cutoff
    receipt["label_references_opened"] = False
    receipt["formal_confirmation_scored"] = False
    (ROOT / "measurement.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
