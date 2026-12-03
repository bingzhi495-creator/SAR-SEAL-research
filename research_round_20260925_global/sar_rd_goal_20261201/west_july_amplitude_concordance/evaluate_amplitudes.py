"""Score West July-only relative-power ranks from the retained ordinary cache."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from concordance import compare

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "west_july_lag_phase_transfer"),
                str(PUBLIC / "west_crosspol_first_mode_july")]
from evaluate import certified_swath, frequencies
from drift import compare as phase_baseline
from run_july import DAY, known_admitted, source
from analysis_july import cv_report, matched_report, pair_up

NAMES = {"shift_vh": "vh_circular_minus2", "scramble_vh": "vh_circular_plus2",
         "score_and_powers": "rd_swath_relative_power_and_stationary_phase"}


def evaluate(data, project):
    cache = source.ordinary(data / "west_pulse_mamba" / f"{DAY}_features.npz")
    with source.load(cache) as old, source.load(
            data / "west_disjoint_consensus_rank" / f"{DAY}_features.npz") as check:
        calls, measured = old["train_calls"], old["train_measured"]
        np.testing.assert_array_equal(calls, check["train_calls"])
        rows, role = known_admitted(data, project, calls)
        available = measured[rows]
        sample = old["train_features"][rows[available]]
    assert sample.shape == (int(available.sum()), 32, 6)
    scores, support = map(np.asarray, zip(*(compare(tokens) for tokens in sample), strict=True))
    enough = support > 0
    role_used = role[available][enough]
    selected = calls[rows[available][enough]]
    sample, scores = sample[enough].astype(float), scores[enough]
    common, swath, overlap = certified_swath(data, project, selected)
    groups = np.unique(selected[common, 1:].astype(int) // 512,
                       return_inverse=True, axis=0)[1]
    power = 10 * sample[:, :, (0, 3)]
    base = np.column_stack((selected[:, 0], power.mean(axis=1)))
    q = sample[:, :, (1, 4)] + 1j * sample[:, :, (2, 5)]
    stationary = np.array([phase_baseline(x)[0] for x in q])
    base_features = np.column_stack((base, power.std(axis=1), stationary))
    primary_role, primary_swath = role_used[common], swath[common]
    matched = matched_report(primary_role, primary_swath, base[common], scores[common])
    for item in matched.values():
        item["result"] = {NAMES.get(k, k): v for k, v in item["result"].items()}
    groups_cv = cv_report(primary_role, primary_swath, base_features[common], scores[common], groups)
    if groups_cv:
        groups_cv["pooled_out_of_fold"] = {
            NAMES.get(k, k): v for k, v in groups_cv["pooled_out_of_fold"].items()}
    a, b = pair_up(primary_role, primary_swath, base[common], np.array([.25, 6., 6.])).T
    contrast = scores[:, 0] - scores[:, 1:].mean(axis=1)
    paired_contrast = contrast[common][a] - contrast[common][b]
    return {
        "day": DAY, "ordinary_cache_compressed_file_bytes": cache.stat().st_size,
        "candidate_rows_checked": len(calls), "known_roles": frequencies(role),
        "measured_roles": frequencies(role[available]), "usable_residual": frequencies(role_used),
        "unique_beam_measured": frequencies(primary_role),
        "covering_swath_counts_0_1_2_3": overlap.tolist(),
        "supported_block_histogram_0_to_4": np.bincount(support, minlength=5).tolist(),
        "physical": {
            "score_median_actual_minus2_plus2": np.median(scores, axis=0).tolist(),
            "actual_minus_mean_shift_median": float(np.median(contrast)),
            "actual_exceeds_shifts": (scores[:, :1] > scores[:, 1:]).sum(axis=0).tolist(),
        },
        "primary_pair_actual_minus_mean_shifts": {
            "ship_minus_nonship_median": (float(np.median(paired_contrast))
                                         if len(paired_contrast) else None),
            "positive": int((paired_contrast > 1.e-10).sum()),
            "negative": int((paired_contrast < -1.e-10).sum()),
        },
        "matched": matched, "cross_validation": groups_cv,
        "raw_signal_bytes_opened": 0, "late_and_formal_identities_scored": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.data, args.project), indent=2, allow_nan=False)
                           + "\n", encoding="utf-8")
