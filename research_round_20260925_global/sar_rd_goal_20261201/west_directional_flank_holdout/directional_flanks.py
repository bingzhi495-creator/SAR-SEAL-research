"""Compare matched and swapped flanks on measured native slant-range Doppler windows."""
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = Path(os.environ.get("SAR_RD_PUBLIC", HERE.parent))
ANCESTOR = PUBLIC / "west_adaptive_complex_robust_location"
PARENT = PUBLIC / "west_adaptive_two_flank_transfer"
RIDGE = PUBLIC / "west_adaptive_guard_ridge_prediction"
ARMS = ("crossed", "center_only", "matched_side", "pooled_near", "power_agreement", "inherited_ridge")
LIMITS = (.80, .85, .90, .94, .97, .99)
MATCHED = (.85, .90, .97)
FAR = np.array((16 - np.arange(6, 15, 2), 16 + np.arange(6, 15, 2)))
NEAR = np.array(((11, 13), (19, 21)))
CENTER = np.arange(15, 18)
GRID = 128


def normalize(values):
    total = values.sum(axis=1, keepdims=True)
    return np.divide(values, total, out=np.zeros_like(values), where=total > 0)


def evaluate(training_power, testing_spectrum, training_spectrum):
    a, b = normalize(np.median(training_spectrum[..., FAR], axis=3)).transpose(2, 0, 1)
    x, y = normalize(testing_spectrum[..., NEAR].sum(axis=3)).transpose(2, 0, 1)
    c = normalize(testing_spectrum[..., CENTER].sum(axis=2))
    pooled = normalize(testing_spectrum[..., NEAR.ravel()].sum(axis=2))

    def similarity(p, q):
        return np.sqrt(p * q).sum(axis=1)

    against_center = np.minimum(similarity(a, c), similarity(b, c))
    matched = np.minimum.reduce((against_center, similarity(a, x), similarity(b, y)))
    crossed = np.minimum.reduce((against_center, similarity(a, y), similarity(b, x)))
    shared = np.minimum.reduce((against_center, similarity(a, pooled), similarity(b, pooled)))
    flank_power = training_power[..., FAR].sum(axis=(1, 3))
    lesser, greater = flank_power.min(axis=1), flank_power.max(axis=1)
    balanced = (lesser > 0) & (greater <= 2 * lesser)
    return np.clip(np.column_stack((crossed, against_center, matched, shared, matched * balanced)), 0, 1)


def scores(waves):
    half = waves.shape[1] // 2
    split = np.asarray(waves, dtype=np.complex128).reshape(len(waves), 2, half, 33)
    transform = np.fft.fft(split * np.hanning(half)[None, None, :, None], n=GRID, axis=2)
    power = abs(transform)**2
    raw_a, raw_b = power.transpose(1, 0, 2, 3)
    a, b = (normalize(raw) for raw in (raw_a, raw_b))
    return np.minimum(evaluate(raw_a, b, a), evaluate(raw_b, a, b))


def load(folder, filename="study.py"):
    return SimpleNamespace(**runpy.run_path(str(folder / filename)))


def check_against_previous(context, reports, inherited):
    previous = inherited["additional"]
    for name in ("ridge", "both_flanks", "either_gate"):
        if reports[name]["point"] != previous[name]["point"]:
            raise ValueError(f"Inherited {name} changed")
    actual = context["selected"]["pooled_near"]
    if actual != inherited["selected"]["both_flanks"]:
        raise ValueError("Inherited all-identity threshold changed")


def report_combinations(context, old_pooled, old_ridge):
    core, rank = context["core"], context["rank"]
    new_value = context["selected"]["matched_side"]
    results = {}
    names = ("ridge", "both_flanks", "either_gate", "new_matched_side", "old_either_or_matched")
    branches = {
        name: {"marks": {}, "by_day": {}} for name in names
    }
    for day, (graph, calls, values) in context["retained"].items():
        old = values[:, -1] > old_ridge
        pooled = values[:, 3] > old_pooled
        new = values[:, 2] > float(new_value) if new_value is not None else np.zeros(len(calls), bool)
        base = core.identities(context["marks"][day])
        roles = core.role_array(graph, calls)
        for name, remove in zip(names, (old, pooled, old | pooled, new, old | pooled | new), strict=True):
            marks = graph.mark(calls[~remove])
            revised = core.identities(marks)
            branches[name]["marks"][day] = marks
            branches[name]["by_day"][day] = dict(
                lost=len(base - revised), gained=len(revised - base),
                removed=int(remove.sum()), removed_nonship=int((remove & (roles == "explicit_nonship")).sum()),
                proposed_outside_old_either=int((new & ~old & ~pooled).sum()),
            )
        observed = np.isfinite(values[:, :5]).all(axis=1)
        day_levels = {}
        for role in ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored"):
            local = values[observed & (roles == role)]
            delta = local[:, 2] - local[:, 0]
            day_levels[role] = {"read": len(local), "matched_gt_crossed": int((delta > 1e-12).sum()),
                "matched_lt_crossed": int((delta < -1e-12).sum()),
                "median_matched_minus_crossed": float(np.median(delta)) if len(delta) else None}
        results.setdefault("directional_readings", {})[day] = day_levels
    for name, branch in branches.items():
        point = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(branch["marks"]), context["cut"],
                                                    context["count"], context["area"])
        results[name] = {"point": point, "by_day": branch["by_day"]}
    return results


def main():
    ancestor, previous, ridge = load(ANCESTOR), load(PARENT, "two_flank.py"), load(RIDGE)
    old_ridge = float(json.loads((RIDGE / "lock.json").read_bytes())["selected"]["sloped"])
    old_pooled = float(json.loads((PARENT / "lock.json").read_bytes())["selected"]["both_flanks"])

    def measure(wave, *unused):
        if not len(wave):
            return np.empty((0, len(ARMS)))
        table = scores(wave)
        pooled = previous.spectrum_scores(wave)[:, 2]
        np.testing.assert_allclose(table[:, 3], pooled, atol=1e-14, rtol=0)
        table[:, 3] = pooled
        return np.column_stack((table, ridge.measure(wave)[:, 0]))

    def post(context):
        results = report_combinations(context, old_pooled, old_ridge)
        inherited = context["read"](PARENT / context["filename"])
        check_against_previous(context, results, inherited)
        return results

    with patch.dict(ancestor.run.__globals__, dict(HERE=HERE, ARMS=ARMS, ACTIVE_ARMS=ARMS[:-1],
            EXTRA_REPORT=post, measure=measure,
            LIMITS=tuple(-x for x in LIMITS), MATCHED=tuple(-x for x in MATCHED))):
        ancestor.main()


if __name__ == "__main__":
    main()
