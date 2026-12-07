"""Measure pure-RD withdrawal with independent pulse budgets for the two fixed gates."""
from collections import Counter
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = Path(os.environ.get("SAR_RD_PUBLIC", HERE.parent))
NESTED = PUBLIC / "west_pooled_ridge_nested_aperture"
POOLED = PUBLIC / "west_adaptive_two_flank_transfer"
RIDGE = PUBLIC / "west_adaptive_guard_ridge_prediction"
ANCESTOR = PUBLIC / "west_adaptive_complex_robust_location"
CAPS = (128, 64, 32)
POOL_THRESHOLD = .94
PEAK_THRESHOLD = .70
ARMS = tuple(f"{name}_{cap}" for name in ("pooled", "ridge") for cap in CAPS) + ("actual_pulses",)


def plans(pooled, ridge):
    p0, p1, p2 = (pooled > POOL_THRESHOLD).T
    r0, r1, r2 = (ridge > PEAK_THRESHOLD).T
    return {
        "all_longest": p0 | r0,
        "pooled64_ridge_longest": p1 | r0,
        "pooled32_ridge_longest": p2 | r0,
        "pooled_longest_ridge64": p0 | r1,
        "pooled_longest_ridge32": p0 | r2,
        "both64": p1 | r1,
        "both32": p2 | r2,
    }


def quota(pulses, early_reject):
    actual = pulses > 0
    skipped = actual & early_reject
    assert not np.any(early_reject & ~actual)
    keep_for_peak = actual & ~skipped
    return {
        "measured_candidates": int(actual.sum()),
        "baseline_pool_pulse_inputs": int(pulses.sum()),
        "limited_pool_pulse_inputs": int(np.minimum(pulses, 64).sum()),
        "baseline_long_ridge_pulse_inputs": int(pulses.sum()),
        "cascaded_long_ridge_pulse_inputs": int(pulses[keep_for_peak].sum()),
        "long_peak_evaluations_skipped": int(skipped.sum()),
        "pulse_count_by_actual_window": dict(sorted(Counter(int(n) for n in pulses[actual]).items())),
    }


def load(folder, filename="study.py"):
    return SimpleNamespace(**runpy.run_path(str(folder / filename)))


def report(context):
    core, rank = context["core"], context["rank"]
    states = {}
    support = {}
    differences = {}
    for day, (graph, calls, values) in context["retained"].items():
        pooled, ridge = values[:, :3], values[:, 3:6]
        p_short = pooled[:, 1] > POOL_THRESHOLD
        longest_ridge = ridge[:, 0] > PEAK_THRESHOLD
        order = plans(pooled, ridge)
        cascaded = p_short | (~p_short & longest_ridge)
        assert np.array_equal(cascaded, order["pooled64_ridge_longest"])
        pulses = np.nan_to_num(values[:, -1], nan=0.).astype(int)
        support[day] = quota(pulses, p_short)
        roles = core.role_array(graph, calls)
        base = core.identities(context["marks"][day])
        original = order["all_longest"]
        differences[day] = {}
        for name, remove in order.items():
            branch = states.setdefault(name, {"marks": {}, "by_day": {}})
            marks = graph.mark(calls[~remove])
            revised = core.identities(marks)
            branch["marks"][day] = marks
            branch["by_day"][day] = dict(
                gained=len(revised-base), lost=len(base-revised), withdrawn=dict(Counter(roles[remove])))
            differences[day][name] = {
                "old_only": dict(Counter(roles[original & ~remove])),
                "new_only": dict(Counter(roles[remove & ~original])),
                "both": dict(Counter(roles[remove & original])),
            }
    result = {}
    for name, state in states.items():
        point = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(state["marks"]), context["cut"],
                                                    context["count"], context["area"])
        result[name] = {"point": point, "by_day": state["by_day"]}
    old = context["read"](NESTED / context["filename"])["additional"]["historical_rules"]
    for new_name, old_name in (("all_longest", "either_128"), ("both64", "either_64"), ("both32", "either_32")):
        assert result[new_name] == old[old_name]
    return {"scores": result, "operation_budget_by_day": support, "withdrawal_changes": differences,
            "scientific_pulse_file_reads_reduced": False, "cascaded_mask_reproduced": True}


def main():
    upstream, pooled, ridge, nested = (load(ANCESTOR), load(POOLED, "two_flank.py"),
            load(RIDGE), load(NESTED, "nested_flank.py"))
    assert float(json.loads((POOLED / "lock.json").read_bytes())["selected"]["both_flanks"]) == POOL_THRESHOLD
    assert float(json.loads((RIDGE / "lock.json").read_bytes())["selected"]["sloped"]) == PEAK_THRESHOLD

    def measure(waves, *unused):
        readings = {}
        limited = [nested.nested(waves, cap) for cap in CAPS]
        for x in limited:
            n = x.shape[1]
            if n not in readings:
                readings[n] = (pooled.spectrum_scores(x)[:, 2], ridge.measure(x)[:, 0])
        return np.column_stack([readings[x.shape[1]][i] for i in range(2) for x in limited]
                               + [np.full(len(waves), waves.shape[1])])

    with patch.dict(upstream.run.__globals__, dict(HERE=HERE, ARMS=ARMS, ACTIVE_ARMS=(),
            EXTRA_REPORT=report, measure=measure, MATCHED=(), LIMITS=())):
        upstream.main()


if __name__ == "__main__":
    main()
