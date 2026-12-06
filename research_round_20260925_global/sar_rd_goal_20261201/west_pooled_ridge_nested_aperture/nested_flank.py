"""Replay frozen pure-RD flank and ridge scores on nested pulse apertures."""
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
PARENT = PUBLIC / "west_adaptive_two_flank_transfer"
ANCESTOR = PUBLIC / "west_adaptive_complex_robust_location"
RIDGE = PUBLIC / "west_adaptive_guard_ridge_prediction"
CAPS = (128, 64, 32)
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
ARMS = tuple(f"{name}_{cap}" for cap in CAPS for name in ("pooled", "ridge", "either"))


def nested(x, cap):
    count = x.shape[1]
    if count <= cap:
        return x
    start = (count - cap) // 2
    return x[:, start:start + cap]


def load(folder, filename="study.py"):
    return SimpleNamespace(**runpy.run_path(str(folder / filename)))


def report(context, pooled_threshold, ridge_threshold):
    rank, core = context["rank"], context["core"]
    branches = {}
    details = {}
    for day, (graph, calls, values) in context["retained"].items():
        ref = core.identities(context["marks"][day])
        roles = core.role_array(graph, calls)
        measured = np.isfinite(values).all(axis=1)
        threshold = np.tile((pooled_threshold, ridge_threshold, .5), len(CAPS))
        rejected = values > threshold
        joint = {cap: rejected[:, 3 * j + 2] for j, cap in enumerate(CAPS)}
        specs = {name: rejected[:, j] for j, name in enumerate(ARMS)}
        specs.update({f"agree_{cap}": joint[128] & joint[cap] for cap in CAPS[1:]})
        for name, mask in specs.items():
            branch = branches.setdefault(name, {"marks": {}, "by_day": {}})
            marks = graph.mark(calls[~mask])
            after = core.identities(marks)
            branch["marks"][day] = marks
            branch["by_day"][day] = dict(lost=len(ref - after), gained=len(after - ref),
                withdrawn=dict(Counter(roles[mask])))
        role_count = lambda mask: dict(Counter(roles[mask]))
        details[day] = {
            "observed": role_count(measured),
            "unmeasured": role_count(~measured),
            "compare": {cap: {
                "both": role_count(joint[128] & joint[cap]),
                "only_longest": role_count(joint[128] & ~joint[cap]),
                "only_capped": role_count(~joint[128] & joint[cap]),
            } for cap in CAPS[1:]},
        }
    outputs = {}
    for name, branch in branches.items():
        point = rank.engine.earlier_score.snapshot(rank.engine.rank_inputs(branch["marks"]), context["cut"],
                                                    context["count"], context["area"])
        outputs[name] = {"point": point, "by_day": branch["by_day"]}
    prior = context["read"](PARENT / context["filename"])["additional"]
    for name, old in (("pooled_128", "both_flanks"), ("ridge_128", "ridge"), ("either_128", "either_gate")):
        if outputs[name]["point"] != prior[old]["point"]:
            raise ValueError(f"Inherited aperture and matcher differ for {name}")
    return {"windows_from_same_physical_waveform": True, "historical_rules": outputs,
            "counts_at_each_overlap": details, "unchanged_thresholds": {
                "pooled": pooled_threshold, "ridge": ridge_threshold}}


def main():
    base, pooled, ridge = load(ANCESTOR), load(PARENT, "two_flank.py"), load(RIDGE)
    pooled_threshold = float(json.loads((PARENT / "lock.json").read_bytes())["selected"]["both_flanks"])
    ridge_threshold = float(json.loads((RIDGE / "lock.json").read_bytes())["selected"]["sloped"])
    assert (pooled_threshold, ridge_threshold) == (.94, .70)

    def measure(waves, *unused):
        readings = []
        cached = {}
        for cap in CAPS:
            x = nested(waves, cap)
            count = x.shape[1]
            if count not in cached:
                p = pooled.spectrum_scores(x)[:, 2]
                r = ridge.measure(x)[:, 0]
                y = (p > pooled_threshold) | (r > ridge_threshold)
                cached[count] = (p, r, y)
            readings.extend(cached[count])
        return np.column_stack(readings)

    def post(context):
        return report(context, pooled_threshold, ridge_threshold)

    # The experiments use the existing signed lock, without repeated threshold fitting.
    with patch.dict(base.run.__globals__, dict(HERE=HERE, ARMS=ARMS, ACTIVE_ARMS=(), EXTRA_REPORT=post,
            measure=measure, MATCHED=(), LIMITS=())):
        base.main()


if __name__ == "__main__":
    main()
