"""Evaluate same-location RD and focused tail scores in a bounded July pilot."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

from tail_map import RADIUS_CELLS, RINGS, readout

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / "west_july_lag_phase_transfer"),
                str(PUBLIC / "west_crosspol_first_mode_july")]
from evaluate import certified_swath, frequencies
from run_july import DAY, known_admitted, source
from analysis_july import cv_report, pair_up

NAMES = {"actual": "three_rings_actual", "shift_vh": "three_rings_focus_rot90",
         "scramble_vh": "near_ring_actual", "score_and_powers": "same_marginals_and_coverage"}
CALIPERS = (("primary", .25, 1.), ("tighter", .15, .7), ("wider", .35, 1.3))


def measure(data, coordinates):
    raw = data / "ossdd_dense_detector" / DAY
    dual = data / "dense_polar_channels" / DAY
    manifest = set(json.loads(source.ordinary(raw / "grid.json").read_bytes())["files"])
    batches = defaultdict(list)
    for i, (row, col) in enumerate(coordinates[:, 1:].astype(int)):
        batches[f"{row // 512 * 512}_{col // 512 * 512}.npz"].append((i, row, col))
    if not set(batches) <= manifest:
        raise ValueError("Missing ordinary registered RD–focused tile")
    receipt = Counter()
    records = {}
    offset = np.arange(-RADIUS_CELLS, RADIUS_CELLS + 1)
    for name, batch in batches.items():
        receipt["ordinary_tile_pairs"] += 1
        receipt["compressed_tile_file_bytes_ceiling"] += sum(
            source.ordinary(folder / name).stat().st_size for folder in (raw, dual))
        with source.load(raw / name) as image, source.load(dual / name) as paired:
            rd, focus, mask, (r0, c0) = (image[k] for k in ("rd", "focused", "domain", "offset"))
            for key in ("domain", "offset", "core"):
                np.testing.assert_array_equal(image[key], paired[key])
            np.testing.assert_array_equal(rd, paired["vh"])
        if rd.shape != focus.shape or rd.shape != mask.shape or mask.dtype != bool:
            raise ValueError("Mismatched common RD and focused pixel support")
        for i, row, col in batch:
            y, x = row - r0 + offset[:, None], col - c0 + offset[None, :]
            if y.min() < 0 or x.min() < 0 or y.max() >= rd.shape[0] or x.max() >= rd.shape[1]:
                receipt["window_not_inside_stored_tile"] += 1
                continue
            support = mask[y, x]
            assert support[RADIUS_CELLS, RADIUS_CELLS]
            result = readout(rd[y, x], focus[y, x], support)
            if result is None:
                receipt["incomplete_common_support"] += 1
            else:
                records[i] = result
    return records, dict(receipt)


def physics(x, strict, marginal):
    gap = x[:, 0] - x[:, 1]
    return dict(
        median_actual_rot90_near=np.median(x, axis=0).tolist() if len(x) else None,
        median_strict90_actual_rot90=np.median(strict, axis=0).tolist() if len(x) else None,
        median_actual_minus_rot90=float(np.median(gap)) if len(x) else None,
        actual_positive=int((x[:, 0] > 1.e-10).sum()),
        actual_greater_than_rotation=int((gap > 1.e-10).sum()),
        actual_less_than_rotation=int((gap < -1.e-10).sum()),
        strict90_positive=int((strict[:, 0] > 1.e-10).sum()),
        nonzero_persistent_marginals_both=int((marginal[:, :2] > 0).all(axis=1).sum()),
    )


def matched_report(role, swath, base, observed):
    summary = {}
    for name, score_cap, contrast_cap in CALIPERS:
        maximum = np.array([score_cap, contrast_cap, contrast_cap])
        a, b = pair_up(role, swath, base, maximum).T
        delta = observed[a] - observed[b]
        stats = {}
        for col, key in enumerate(("actual", "shift_vh", "scramble_vh")):
            vector = delta[:, col]
            positives = int((vector > 1.e-10).sum())
            negatives = int((vector < -1.e-10).sum())
            stats[NAMES[key]] = dict(
                ship_minus_nonship_median=float(np.median(vector)) if len(vector) else None,
                positive=positives, negative=negatives, tie=len(vector) - positives - negatives,
                two_sided_sign_p=float(binomtest(positives, positives + negatives).pvalue)
                if positives + negatives else None)
        summary[name] = dict(pairs=len(a), by_swath=dict(Counter(swath[a])),
                             median_abs_match_difference=np.median(abs(base[a] - base[b]), axis=0).tolist()
                             if len(a) else None, result=stats)
    return summary


def evaluate(data, project):
    with source.load(data / "west_disjoint_consensus_rank" / f"{DAY}_features.npz") as bank:
        calls = bank["train_calls"]
    rows, role = known_admitted(data, project, calls)
    values, receipt = measure(data, calls[rows])
    if not values:
        raise ValueError("No same-support ring tails found")
    sampled = np.array(list(values))
    positions = calls[rows[sampled]]
    ready_role = role[sampled]
    contrast, marginal, observed, strict = map(np.asarray, zip(*values.values(), strict=True))
    common, swath, overlap = certified_swath(data, project, positions)
    base = np.column_stack((positions[:, 0], contrast))
    group = np.unique(positions[common, 1:].astype(int) // 512, return_inverse=True, axis=0)[1]
    matching = matched_report(ready_role[common], swath[common], base[common], observed[common])
    a, b = pair_up(ready_role[common], swath[common], base[common], np.array([.25, 1., 1.])).T
    increase = (observed[:, 0] - observed[:, 1])[common]
    d = increase[a] - increase[b]
    cv = cv_report(ready_role[common], swath[common], np.column_stack((base, marginal))[common],
                   observed[common], group)
    if cv is not None:
        cv["pooled_out_of_fold"] = {NAMES[k]: v for k, v in cv["pooled_out_of_fold"].items()}
    return {
        "day": DAY, "receipt": receipt, "ring_nominal_cells": [int(r.sum()) for r in RINGS],
        "known_roles": frequencies(role), "core_and_all_rings_supported": frequencies(ready_role),
        "joint_and_unique_swath": frequencies(ready_role[common]), "covering_swath_counts": overlap.tolist(),
        "physical": {"all": physics(observed, strict, marginal),
                     **{name: physics(observed[ready_role == i], strict[ready_role == i], marginal[ready_role == i])
                        for i, name in enumerate(("explicit_nonship", "ship"), 1)}},
        "matched": matching, "primary_actual_minus_rotation_in_pairs": {
            "ship_minus_nonship_median": float(np.median(d)) if len(d) else None,
            "positive": int((d > 1.e-10).sum()), "negative": int((d < -1.e-10).sum()),
        },
        "cross_validation": cv, "raw_waveform_bytes_opened": 0, "late_and_formal_identities_scored": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.data, args.project), indent=2, allow_nan=False)
                           + "\n", encoding="utf-8")
