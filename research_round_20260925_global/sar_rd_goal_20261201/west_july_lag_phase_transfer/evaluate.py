"""Assess residual drift in the retained ordinary July pulse-sequence bank."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from drift import candidate

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_crosspol_first_mode_july"))
from run_july import DAY, known_admitted, source
from analysis_july import cv_report, matched_report
from early_reference import SCENE_FILES, chart_corners, inverse_utm, recover_grid


RENAME = {"shift_vh": "within_half_seed613", "scramble_vh": "within_half_seed857",
          "score_and_powers": "rd_score_power_ratios_and_stationary_phase"}


def coverage(corners, coordinates):
    # The four published geographic corners are in cyclic order.
    sides = np.roll(corners, -1, axis=0) - corners
    offsets = coordinates[:, None] - corners
    wedge = sides[:, 0] * offsets[:, :, 1] - sides[:, 1] * offsets[:, :, 0]
    return np.all(wedge >= -1.e-12, axis=1) | np.all(wedge <= 1.e-12, axis=1)


def certified_swath(data, project, calls):
    scene = json.loads(source.ordinary(project / SCENE_FILES[DAY]).read_bytes())
    grid = recover_grid(project, data, DAY, scene["product"])
    coordinates = inverse_utm(grid.origin + 20 * np.column_stack((calls[:, 2] + .5,
                                                                   -calls[:, 1] - .5)), grid.zone)
    with source.load(data / "native_rd_chart_rerank/derived" / f"{DAY}_chart.npz") as roster:
        by_chart = list(zip(roster["ids"], roster["swath"], strict=True))
    by_beam = np.zeros((len(calls), 3), dtype=bool)
    for chart, beam in by_chart:
        corners = chart_corners(project, chart, scene["product"])
        if corners.shape != (4, 2) or not 1 <= beam <= 3:
            raise ValueError("Expected four ordinary corners and a registered IW swath")
        by_beam[:, beam - 1] |= coverage(corners, coordinates)
    unique = by_beam.sum(axis=1) == 1
    return unique, (1 + by_beam.argmax(axis=1)).astype(str), np.bincount(by_beam.sum(axis=1), minlength=4)


def frequencies(role):
    return {"ship": int((role == 2).sum()), "explicit_nonship": int((role == 1).sum())}


def evaluate(data, project):
    cache = source.ordinary(data / "west_pulse_mamba" / f"{DAY}_features.npz")
    with source.load(cache) as old, source.load(
            data / "west_disjoint_consensus_rank" / f"{DAY}_features.npz") as reference:
        calls, measured = old["train_calls"], old["train_measured"]
        np.testing.assert_array_equal(calls, reference["train_calls"])
        rows, role = known_admitted(data, project, calls)
        available = measured[rows]
        if not available.any():
            raise ValueError("Known July roles lack data in the ordinary cache")
        observation = old["train_features"][rows[available]]
    assert observation.shape == (int(available.sum()), 32, 6)
    power, stationary, gains = map(np.asarray, zip(*(candidate(tokens, row)
                                      for tokens, row in zip(observation, rows[available], strict=True)),
                                                  strict=True))
    covariates = np.column_stack((calls[rows[available], 0], power))
    actual_calls = calls[rows[available]]
    unique, swath, overlap = certified_swath(data, project, actual_calls)
    supported_role = role[available]
    test_role = supported_role[unique]
    x = covariates[unique]
    mode = gains[unique]
    group = np.unique(actual_calls[unique, 1:].astype(int) // 512,
                      axis=0, return_inverse=True)[1]
    paired = matched_report(test_role, swath[unique], x, mode)
    for design in paired.values():
        design["result"] = {RENAME.get(k, k): v for k, v in design["result"].items()}
    blocked = cv_report(test_role, swath[unique],
                        np.column_stack((x, stationary[unique])), mode, group)
    if blocked is not None:
        blocked["pooled_out_of_fold"] = {
            RENAME.get(k, k): v for k, v in blocked["pooled_out_of_fold"].items()}
    return {
        "day": DAY,
        "ordinary_cache_compressed_file_bytes": cache.stat().st_size,
        "original_candidates_checked": len(calls), "known": frequencies(role),
        "measured": frequencies(supported_role), "unique_beam_measured": frequencies(test_role),
        "covering_swath_counts_0_1_2_3": overlap.tolist(),
        "known_by_certified_swath": {s: frequencies(test_role[swath[unique] == s])
                                   for s in np.unique(swath[unique])},
        "physical": {
            "stationary_projection_median_by_pol": np.median(stationary, axis=0).tolist(),
            "drift_gain_median_actual_two_sham": np.median(gains, axis=0).tolist(),
            "drift_gain_positive_actual_two_sham": (gains > 0).sum(axis=0).tolist(),
            "drift_gain_over_each_sham_candidates": (gains[:, :1] > gains[:, 1:]).sum(axis=0).tolist(),
        },
        "matched": paired, "cross_validation": blocked,
        "raw_signal_bytes_opened": 0, "late_and_formal_identities_scored": False,
    }


if __name__ == "__main__":
    argp = argparse.ArgumentParser(description=__doc__)
    argp.add_argument("data", type=Path)
    argp.add_argument("project", type=Path)
    argp.add_argument("--output", type=Path, default=HERE / "results.json")
    args = argp.parse_args()
    args.output.write_text(json.dumps(evaluate(args.data, args.project), allow_nan=False, indent=2)
                           + "\n", encoding="utf-8")
