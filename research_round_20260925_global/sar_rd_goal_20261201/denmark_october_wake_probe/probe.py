"""Blind bright/dark line diagnostic of completed ordinary group-10 RD alarms."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "denmark_october_focus_control"))
import measure as focus
from halo import STENCIL, by_tile, ground_pixels

CAP = 20 << 20
ANGLES = 64
FLANK_M = 64.0
CORE_M = 75.0
NEAR = np.arange(96, 161, 16)
TEST = np.arange(208, 385, 16)
FAR = np.arange(432, 529, 16)
RADII = np.concatenate((NEAR, TEST, FAR))
ROTATE = np.array([0, ANGLES // 4, ANGLES // 2, 3 * ANGLES // 4])
MIN_DB = 0.5
MIN_RUN = 7


def geometry(anchors):
    direction = np.arange(ANGLES) * (2 * np.pi / ANGLES)
    flank = np.arcsin(FLANK_M / RADII)
    orientation = direction[:, None, None] + flank[None, :, None] * np.array([-1., 0., 1.])
    steps = RADII[None, :, None, None] * np.stack((np.cos(orientation), np.sin(orientation)), axis=-1)
    return anchors[:, None, None, None, :] + steps


def target_tiles(reader, points):
    ids, row, col = ground_pixels(reader, points).T
    dy, dx = row % reader.tile_height, col % reader.tile_width
    interior = (dy > 0) & (dy < reader.tile_height - 1) & (dx > 0) & (dx < reader.tile_width - 1)
    inner = by_tile(reader, ids[interior], row[interior], col[interior])
    y, x = row[~interior, None] + STENCIL[:, 0], col[~interior, None] + STENCIL[:, 1]
    seams = by_tile(reader, np.arange(len(y) * 9), y.ravel(), x.ravel())
    required = sorted(set(inner) | set(seams))
    return len(required), sum(reader.page.databytecounts[tile] for tile in required)


def longest_run(above):
    edges = np.flatnonzero(np.diff(np.r_[False, above, False].astype(int)))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def evaluate(db):
    near, test, far = np.split(db, [len(NEAR), len(NEAR) + len(TEST)], axis=2)
    signs = np.array([1., -1.])
    sides = np.array([0, 2])
    scores = []
    for train in (near, far):
        diff = train[..., 1:2] - train[..., sides]
        signed = np.min(diff[:, :, None, :, :] * signs[None, None, :, None, None], axis=-1)
        scores.append(np.median(signed, axis=-1))
    train_scores = np.minimum(*scores)
    finite_train = np.isfinite(train_scores)
    best = np.argmax(np.where(finite_train, train_scores, -np.inf).reshape(len(db), -1), axis=1)
    chosen_direction, chosen_sign = best // len(signs), best % len(signs)
    sufficient = np.max(np.where(finite_train, train_scores, -np.inf), axis=(1, 2)) >= MIN_DB
    controls = (chosen_direction[:, None] + ROTATE) % ANGLES
    middle = test[np.arange(len(db))[:, None], controls]
    complete = np.isfinite(middle).all(axis=(1, 2, 3))
    kept = sufficient & complete
    supported = middle[kept]
    diff = supported[..., 1:2] - supported[..., sides]
    on_line = np.min(diff * signs[chosen_sign[kept], None, None, None], axis=-1)
    selected = []
    for ray in np.moveaxis(on_line, 1, 0):
        median = np.median(ray, axis=1)
        run = np.array([longest_run(line >= MIN_DB) for line in ray], dtype=int)
        selected.append(((median >= MIN_DB) & (run >= MIN_RUN), median, run))
    labels = ("selected", "rotate_90", "reflected_180", "rotate_270")
    rates = {}
    for label, (passing, median, run) in zip(labels, selected, strict=True):
        rates[label] = {
            "examined": int(kept.sum()), "passing": int(passing.sum()),
            "median_of_holdout_bilateral_contrast_db": float(np.median(median)) if len(median) else None,
            "longest_run_samples": int(np.max(run, initial=0)),
        }
    return {
        "anchors": len(db), "anchors_with_finite_training": int(finite_train.any(axis=(1, 2)).sum()),
        "passed_both_training_ends": int(sufficient.sum()), "paired_complete_holdout": int(kept.sum()),
        "holdout": rates, "selected_passing_bright": int((selected[0][0] & (chosen_sign[kept] == 0)).sum()),
        "selected_passing_dark": int((selected[0][0] & (chosen_sign[kept] == 1)).sum()),
        "any_rotation_passes": int(np.any(np.vstack([entry[0] for entry in selected[1:]]), axis=0).sum()),
        "selected_only_passes": int((selected[0][0] & ~np.any(np.vstack([entry[0] for entry in selected[1:]]), axis=0)).sum()),
    }


def measure(data):
    source = focus.archive(data)
    anchors = np.unique(np.vstack([source[k] for k in focus.FIELDS[1:]]), axis=0)
    old = focus.read_json(PUBLIC / "denmark_october_focus_control/comparison.json")
    if len(anchors) != 14 or len(anchors) != old["sampled_alarms"]["unique_union"]["alarm_count"]:
        raise ValueError("Expected the prior 14 locked ordinary anchors")

    points = geometry(anchors)
    to_utm = Transformer.from_crs(focus.BANK_EPSG, focus.GRD_SAMPLER_EPSG, always_xy=True)
    projected = focus.transform_xy(to_utm, points)
    near_core = cKDTree(source["core"]).query(points)[0] <= CORE_M
    cache = HERE / "nonexistent_cog_cache"
    if cache.exists() or cache.is_symlink():
        raise ValueError("Unexpected existing cache path")
    vv = focus.PolarGRD(focus.GRD, focus.MEASUREMENT, focus.ANNOTATION, focus.ZONE, cache,
                        polarization="VV", fetch=True, max_network_bytes=CAP)
    count, compressed = target_tiles(vv, projected)
    planned = vv.network_bytes + compressed
    result = {
        "date": focus.DATE, "group": focus.GROUP, "grd": focus.GRD, "grd_stac": focus.GRD_ITEM,
        "anchors": len(anchors), "directions": ANGLES, "flank_lateral_m": FLANK_M,
        "max_rd_core_distance_m": CORE_M, "near_m": NEAR.tolist(), "holdout_m": TEST.tolist(),
        "far_m": FAR.tolist(), "test_min_db": MIN_DB, "train_each_end_min_db": MIN_DB,
        "test_min_adjacent_samples": MIN_RUN, "min_sequential_span_m": int((MIN_RUN - 1) * (TEST[1] - TEST[0])),
        "compressed_all_required_tile_bytes": compressed, "required_tiles": count,
        "planned_grd_bytes": planned, "cap_bytes": CAP, "ais_read": False, "rasters_written": False,
    }
    if planned > CAP:
        return dict(result, status="GEOMETRY_AND_BUDGET_ONLY", bytes_transferred=vv.network_bytes)

    _, _, values = vv.sample(projected)
    finite = np.isfinite(values)
    values = np.where(near_core, values, np.nan)
    return dict(result, status="MEASURED", points=int(values.size), grd_finite=int(finite.sum()),
                common_finite=int(np.isfinite(values).sum()), sample_read=vv.receipt, line=evaluate(values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "measurement.json")
    args = parser.parse_args()
    output = measure(args.data_root.resolve())
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
