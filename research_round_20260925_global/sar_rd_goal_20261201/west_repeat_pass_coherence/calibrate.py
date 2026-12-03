"""Calibrate lowering-only seasonal coherence at the fixed cutoff, then replay."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from probe import (
    EXTRA, LATE, ORIGINAL_HIGH, ROOT, SCOPES, audit, sample, scene_for, two_dates,
)
from early_reference import references
from west_budget_recovery.replay import curve, snapshot, turnover

EARLY = ("20200719", "20200724")
WIDTH = (0.0, 0.25, 0.5, 1.0, 2.0)
TARGET = 71
FEATURES = ("center", "east", "north", "west", "south")
LOW, HIGH = 0.15, 0.60


def dump(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def deduct(active, values, column, width):
    common = (values > 0).all(axis=1)
    strength = np.clip((values[:, column] / 100. - LOW) / (HIGH - LOW), 0., 1.)
    adjusted = active.copy()
    adjusted[:, 0] -= width * strength * common
    return adjusted[adjusted[:, 0] >= ORIGINAL_HIGH]


def counts(marks):
    tally = Counter(role for _, role in marks)
    return {"tp": tally["tp"], "fp": sum(tally[x] for x in EXTRA), "roles": dict(tally)}


def official_mark(mark_scene, revised, position, truth):
    marks, merged = mark_scene(
        truth, [(float(score), position[r, c], 0) for score, r, c in revised]
    )
    if merged:
        raise ValueError("A frozen deduplicated candidate was merged")
    return marks


def calibrate(data, project):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    measurements, tiles = sample(data, project, EARLY, cap_tiles=16)
    groups, nship = {}, 0
    info = {}
    for day in EARLY:
        _, _, active, values = measurements[day, "full"]
        truth, grid = references(project, data, day)
        xyz = grid(active[:, 1], active[:, 2])
        nship += sum(role == "ship" for role, _ in truth)
        listed = two_dates(project, xyz)
        position = dict(zip(map(tuple, active[:, 1:]), xyz, strict=True))
        groups[day] = (truth, active, values, listed, position)
        info[day] = {"candidates": len(active), "common": int((values > 0).all(axis=1).sum())}
    if nship != 88:
        raise ValueError("Known July reference denominator changed")
    target, hard = {}, {}
    for context in ("raw", "catalogue"):
        table = {}
        selected_hard = []
        by_day = {}
        for day, (truth, active, values, listed, position) in groups.items():
            common = (values > 0).all(axis=1)
            passed = ~listed if context == "catalogue" else np.ones(len(active), dtype=bool)
            veto = common & (values[:, 0] >= round(100 * HIGH))
            marks = official_mark(mark_scene, active[passed & ~veto], position, truth)
            by_day[day] = counts(marks)
            selected_hard.extend(marks)
        frozen_hard = counts(selected_hard)
        hard[context] = {
            **frozen_hard, "by_day": by_day, "threshold": HIGH,
            "eligible_at_71_over_88": frozen_hard["tp"] >= TARGET,
        }
        for col, feature in enumerate(FEATURES):
            tests = []
            for width in WIDTH:
                final = []
                for truth, active, values, listed, position in groups.values():
                    passed = ~listed if context == "catalogue" else np.ones(len(active), dtype=bool)
                    revised = deduct(active[passed], values[passed], col, width)
                    final.extend(official_mark(mark_scene, revised, position, truth))
                tests.append({"width": width, **counts(final)})
            eligible = [test for test in tests if test["tp"] >= TARGET]
            best = min(eligible, key=lambda test: (test["fp"], -test["tp"], test["width"]))
            table[feature] = {"trials": tests, "chosen": best}
        target[context] = table
    dump("lock.json", {
        "calibration_days": EARLY, "known_ships": nship, "required_hits": TARGET,
        "input_cutoff": float(ORIGINAL_HIGH), "penalty_coherence_start_full": [LOW, HIGH],
        "missing": "common-support fallback preserves original score",
        "historical_development_diagnostic_already_seen": True,
        "no_late_references_opened_during_calibration": True,
        "tiles_processed_in_memory": sum(tile["bytes"] for tile in tiles.values()),
        "sample_coverage": info, "locks": target, "declared_hard_gate_check": hard,
        "formal_confirmation_scored": False,
    })


def replay(data, project):
    settings = json.loads((ROOT / "lock.json").read_text(encoding="utf-8"))
    if settings["input_cutoff"] != ORIGINAL_HIGH or not settings["no_late_references_opened_during_calibration"]:
        raise ValueError("July threshold receipt mismatch")
    shots, _ = sample(data, project)
    outcome = {}
    for scope, (area, ships) in SCOPES.items():
        scenes, candidates = {}, {}
        for day in LATE:
            calls, origin, active, values = shots[day, scope]
            scene = scene_for(calls, audit.references(project, data, day, origin)[scope], origin)
            scenes[day] = scene
            listed = two_dates(project, scene.positions)[calls[:, 0] >= ORIGINAL_HIGH]
            candidates[day] = active, values, listed
        outcome[scope] = {}
        for method, chosen in settings["locks"].items():
            baseline = {}
            for day, (active, values, listed) in candidates.items():
                baseline[day] = scenes[day].mark(active[~listed] if method == "catalogue" else active)
            base, base_ids = snapshot(baseline, scenes, ORIGINAL_HIGH)
            tests = {}
            for i, feature in enumerate(FEATURES):
                width = chosen[feature]["chosen"]["width"]
                marks = {}
                for day, (active, values, listed) in candidates.items():
                    included = ~listed if method == "catalogue" else np.ones(len(active), dtype=bool)
                    adjusted = deduct(active[included], values[included], i, width)
                    marks[day] = scenes[day].mark(adjusted)
                fixed, ids = snapshot(marks, scenes, ORIGINAL_HIGH)
                retrospective = curve(marks, int(area // 1000), (4 * ships + 4) // 5)
                tests[feature] = {
                    "width": width, "fixed": fixed,
                    "changes": turnover(base_ids, ids, scenes),
                    "retrospective_at_target": snapshot(marks, scenes, retrospective["at_target"])[0]
                        if retrospective["at_target"] is not None else None,
                    "retrospective_area_and_precision": snapshot(marks, scenes, retrospective["area_precision90"])[0]
                        if retrospective["area_precision90"] is not None else None,
                }
            outcome[scope][method] = {"baseline": base, "tests": tests}
    dump("calibrated_replay.json", {
        "formal_confirmation_scored": False,
        "observations": outcome,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "replay"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    {"calibrate": calibrate, "replay": replay}[args.mode](args.data, args.project)


if __name__ == "__main__":
    main()
