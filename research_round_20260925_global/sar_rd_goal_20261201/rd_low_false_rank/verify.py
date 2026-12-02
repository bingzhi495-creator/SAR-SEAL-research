"""Verify stored late-date score rows and logit-span bounds using separate calculations."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from margin import inspect, WIDTHS
from train import ARMS, HERE, original, prior, SEEDS


def match_by_augmenting_paths(scene, threshold, inclusive=False):
    owners = {}

    def take(row, seen):
        for ref in scene["links"][row]:
            if ref in seen:
                continue
            seen.add(ref)
            if ref not in owners or take(owners[ref], seen):
                owners[ref] = row
                return True
        return False

    active = (scene["scores"] >= threshold if inclusive else scene["scores"] > threshold)
    for ix in np.flatnonzero(active):
        take(ix, set())
    return len(owners)


def check_width(data):
    stored = prior.get(HERE / "width_bound.json")
    count = 0
    for scope, days in inspect(data).items():
        benchmark = stored[scope]
        for definition in ("confirmed", "benchmark"):
            actual = benchmark[definition]
            negatives = sorted((float(score) for scene in days.values()
                                for score, chosen in zip(scene["scores"], scene[definition])
                                if chosen), reverse=True)
            floor = negatives[benchmark["extra_budget"]]
            assert floor == actual["negative_floor"]
            assert len(negatives) == actual["negative_count"]
            critical = actual["critical_original_score"]
            assert floor - critical == actual["strict_width_boundary"]
            for day, scene in days.items():
                for width in WIDTHS:
                    replay = match_by_augmenting_paths(scene, floor - width)
                    assert replay == actual["upper_at_width"][str(width)]["by_day"][day]
                    count += 1
                assert match_by_augmenting_paths(scene, critical) == (
                    actual["strict_original_score_prefix"]["by_day"][day])
                assert match_by_augmenting_paths(scene, critical, True) == (
                    actual["inclusive_original_score_prefix"]["by_day"][day])
                count += 2
    return count


def predict_double(x, store, arm, seed):
    p = f"{arm}_{seed}_layer"
    # Float64 and direct rowwise sums give a separate affine evaluation.
    first = (x[:, None, :] * store[p + "0_weight"][None]).sum(axis=2) + store[p + "0_bias"]
    return (np.tanh(first) * store[p + "1_weight"]).sum(axis=1) + float(store[p + "1_bias"][0])


def check_scores(data):
    maximum = 0.
    n = 0
    scope_widths = {k: {model: [] for model in ARMS} for k in ("full", "sub")}
    digest = hashlib.sha256((HERE / "thresholds.json").read_bytes()).hexdigest()
    with np.load(data / HERE.name / "weights.npz", allow_pickle=False) as store:
        for day in (*prior.EARLY, *prior.LATER):
            late = day in prior.LATER
            if late:
                assert digest == prior.get(HERE / f"scores_{day}.json")["july_locks_sha256"]
            with np.load(data / prior.prior.HERE.name / f"{day}_features.npz") as features:
                for scope in (("full", "sub") if late else ("full",)):
                    calls = original(day, data, scope)
                    x = np.column_stack([calls[:, 0], features[scope + "_features"][:, :24]])
                    x = np.clip((x.astype("f8") - store["center"]) / store["scale"], -5, 5)
                    suffix = "_sub" if scope == "sub" else ""
                    with np.load(data / HERE.name / f"{day}{suffix}_calls.npz") as scan:
                        np.testing.assert_array_equal(calls, scan["ordinary"])
                        base_sorted = np.lexsort((calls[:, 2], calls[:, 1]))
                        for arm in ARMS:
                            forecast = np.mean([predict_double(x, store, arm, seed)
                                                for seed in SEEDS], axis=0)
                            real = scan[arm]
                            ix = np.lexsort((real[:, 2], real[:, 1]))
                            np.testing.assert_array_equal(calls[base_sorted, 1:], real[ix, 1:])
                            diff = real[ix, 0] - calls[base_sorted, 0]
                            maximum = max(maximum, float(np.max(abs(diff - forecast[base_sorted]))))
                            if late:
                                scope_widths[scope][arm].append((float(diff.min()), float(diff.max())))
                            n += len(ix)
    assert maximum < 2e-5
    widths = {scope: {k: max(b for _, b in values) - min(a for a, _ in values)
                      for k, values in arms.items()} for scope, arms in scope_widths.items()}
    return dict(score_rows_compared=n, max_absolute_score_difference=maximum,
                late_measured_residual_span=widths, common_july_lock_sha256=digest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    prior.HERE = HERE
    prior.put("verification.json", dict(width_by_day_matches=check_width(args.data),
                                        **check_scores(args.data)))
