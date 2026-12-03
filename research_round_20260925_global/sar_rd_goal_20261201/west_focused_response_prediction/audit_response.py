"""Check directional prediction on strict and weaker public West development candidates."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linear_sum_assignment

from response import ARMS, HALF_PATCH, measure


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / name) for name in ("west_incidence_strata", "west_grd_novelty")]
from incidence_rule import audit, inverse_utm, read_geometry, read_calls, scene_for, two_dates, LATE, ORIGINAL_HIGH
from early_reference import utm


def direction(raster, projection, zone):
    native = raster.pixel(inverse_utm(projection, zone))
    valid = np.isfinite(native).all(axis=1)
    axes = np.full_like(projection, np.nan)
    ahead = native[valid] + [5., 0.]
    behind = native[valid] - [5., 0.]
    a, b = [raster.evaluate(key)[0] for key in (ahead, behind)]
    en = utm(a[:, 1], a[:, 0], zone) - utm(b[:, 1], b[:, 0], zone)
    axes[valid] = np.column_stack((-en[:, 1], en[:, 0])) / np.linalg.norm(en, axis=1)[:, None]
    return axes


def quantiles(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [.1, .5, .9]).tolist() if len(finite) else None


def group_summary(metrics, contrast, counts):
    ready = counts > 0
    delta_rot = metrics[:, 0] - metrics[:, 1]
    delta_direct = metrics[:, 0] - metrics[:, 2]
    return {
        "objects": len(counts), "ready": int(ready.sum()),
        "common_pixels_p10_median_p90": quantiles(counts[ready]),
        "rd_focus_peak_db_p10_median_p90": [quantiles(contrast[:, k]) for k in range(2)],
        "whole_holdout_r2_p10_median_p90": {arm: quantiles(metrics[:, k, 0]) for k, arm in enumerate(ARMS)},
        "outer_holdout_r2_p10_median_p90": {arm: quantiles(metrics[:, k, 1]) for k, arm in enumerate(ARMS)},
        "observed_axis_minus_rotated": [quantiles(delta_rot[:, k]) for k in range(2)],
        "observed_axis_minus_unblurred": [quantiles(delta_direct[:, k]) for k in range(2)],
        "positive_observed_axis_minus_rotated": (delta_rot > 1.e-10).sum(axis=0).tolist(),
    }


def matched(metrics, contrast, counts, scores, shore, positive, negative):
    pos = np.flatnonzero(positive & (counts > 0))
    neg = np.flatnonzero(negative & (counts > 0))
    if not len(pos) or not len(neg):
        return {"matches": 0}
    x = np.column_stack((scores, contrast))
    widths = np.array([.5, 5., 5.])
    delta = abs(x[pos, None] - x[neg][None, ...])
    allowed = (delta <= widths).all(axis=-1) & (shore[pos, None] == shore[neg][None, :])
    cost = np.where(allowed, np.linalg.norm(delta / widths, axis=-1), 10_000.)
    row, col = linear_sum_assignment(cost)
    admissible = allowed[row, col]
    ids, targets = pos[row[admissible]], neg[col[admissible]]
    if not len(ids):
        return {"matches": 0}
    effect = metrics[:, 0] - metrics[:, 1]
    diff = effect[targets] - effect[ids]
    return dict(
        matches=len(ids), median_absolute_raw_score_rd_focus_db_delta=np.median(abs(x[ids] - x[targets]), axis=0).tolist(),
        nonship_minus_ship_of_observed_minus_rotated=[quantiles(diff[:, k]) for k in range(2)],
        nonship_stronger_count=(diff > 1.e-10).sum(axis=0).tolist(),
        ship_stronger_count=(diff < -1.e-10).sum(axis=0).tolist(),
    )


def read_day(data, project, day, source, cutoff, expected, width, no_cache):
    calls, zone, origin = read_calls(data, project, day, "full")
    graph = scene_for(calls, audit.references(project, data, day, origin)["full"], origin)
    veto = two_dates(project, graph.positions)
    high = [(score, role, i) for score, role, _, i in graph.mark(calls[~veto])
            if score >= ORIGINAL_HIGH]
    keep_roles = {"tp", "explicit_nonship"}
    take = [(score, role, i) for score, role, i in high if role in keep_roles or score >= cutoff]
    assert Counter(role for score, role, _ in take if score >= cutoff) == expected
    ids = np.array([i for _, _, i in take])
    roles = np.array([role for _, role, _ in take])
    score = calls[ids, 0]
    is_strict = score >= cutoff
    child = calls[ids, 1:].astype(int) * 2 + 1
    centers = origin + 20 * np.column_stack((calls[ids, 2] + .5, -calls[ids, 1] - .5))
    with np.load(audit.ordinary(data / "coastal_working_point" / f"{day}_full_supported.npz"), allow_pickle=False) as b:
        np.testing.assert_array_equal(calls[:, 1:], b["coordinates"])
        np.testing.assert_array_equal(calls[:, 0], b["score"])
        shore = b["band"][ids]
    raster, _, receipt = read_geometry(source["groups"][2][0], no_cache)
    axes = direction(raster, centers, zone)
    path = audit.ordinary(data / "dense_later_replay" / day / "cells10.npy")
    image = np.load(path, mmap_mode="r", allow_pickle=False)
    assert image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.int16
    results, contrast = np.full((len(ids), 3, 2), np.nan), np.full((len(ids), 2), np.nan)
    support = np.zeros(len(ids), dtype=int)
    patch_bytes = 0
    for i, ((row, col), axis) in enumerate(zip(child, axes, strict=True)):
        radius = HALF_PATCH
        if not np.isfinite(axis).all() or min(row, col) < radius:
            continue
        if row + radius >= image.shape[0] or col + radius >= image.shape[1]:
            continue
        patch = np.array(image[row-radius:row+radius+1, col-radius:col+radius+1])
        patch_bytes += patch.nbytes
        record = measure(patch, axis, width)
        if record is None:
            continue
        fit, contrast[i], support[i] = record
        results[i] = np.array([fit[arm] for arm in ARMS])
    del image
    classes = {
        "strict_known_nonship": is_strict & (roles == "explicit_nonship"),
        "strict_unmatched": is_strict & (roles == "unmatched"),
        "strict_matched_ship": is_strict & (roles == "tp"),
        "high_found_strict_missed_ship": ~is_strict & (roles == "tp"),
        "below_strict_high_known_nonship": ~is_strict & (roles == "explicit_nonship"),
    }
    output = dict(
        axis_annotation=receipt,
        image_bytes_requested_via_candidate_slices=patch_bytes,
        day_nominal_fwhm_m=width,
        candidate_cohorts={k: group_summary(results[s], contrast[s], support[s]) for k, s in classes.items()},
        pairings={
            "strict_known_nonship_and_strict_ship": matched(results, contrast, support, score, shore,
                classes["strict_matched_ship"], classes["strict_known_nonship"]),
            "high_below_strict_known_nonship_and_ship": matched(results, contrast, support, score, shore,
                classes["high_found_strict_missed_ship"], classes["below_strict_high_known_nonship"]),
        },
    )
    return output, (results, contrast, support, classes)


def run(data, project):
    sources = audit.read(PUBLIC / "west_grd_novelty/sources.json")
    widths = audit.read(PUBLIC / "native_psf_shape/results.json")
    point = audit.read(PUBLIC / "west_grd_tile_recovery/results.json")["scopes"]["full"]["methods"]["catalogue"]["locked"]["cal_strict"]
    figures, combined = {}, {}
    with TemporaryDirectory(prefix="ordinary_focus_axis_") as place:
        with ThreadPoolExecutor(max_workers=2) as workers:
            pending = {
                day: workers.submit(read_day, data, project, day, sources[day], point["threshold"],
                    point["days"][day], widths[day]["widths"]["64"]["axis_fwhm_m"][1], Path(place))
                for day in LATE
            }
            for day, f in pending.items():
                figures[day], combined[day] = f.result()
        assert not any(Path(place).iterdir())
    groups = next(iter(combined.values()))[-1]
    totals = {}
    for group in groups:
        arrays = [tuple(arr[parts[group]] for arr in (m, c, n)) for m, c, n, parts in combined.values()]
        totals[group] = group_summary(*(np.concatenate(items) for items in zip(*arrays, strict=True)))
    return dict(
        retrospective_fixed_catalogue_strict_cutoff=point["threshold"],
        no_role_labels_changed=True, no_retrained_model=True, formal_confirmation_scored=False,
        published_hann_width_used_as_approximation_of_projected_rd=True, raw_waveform_bytes_opened=0,
        pooled=totals, dates=figures,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = list(map(str, (args.project / "tools_local", args.project, args.project / "power_rd_projection")))
    result = run(args.data, args.project)
    path = HERE / "results.json"
    output = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if args.check:
        assert path.read_bytes() == output
    else:
        path.write_bytes(output)
