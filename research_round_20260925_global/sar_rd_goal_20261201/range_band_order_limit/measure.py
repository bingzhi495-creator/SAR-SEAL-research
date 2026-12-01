"""Attainable sea-detection counts if chart-dependent cutoffs may also vary by nominal range band."""
import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
prior_path = HERE.parent / "chart_order_limit"
sys.path.insert(0, str(prior_path))
import bounds

enum_spec = importlib.util.spec_from_file_location("chart_prefix_verification", prior_path / "verify.py")
enumerator = importlib.util.module_from_spec(enum_spec)
enum_spec.loader.exec_module(enumerator)


def partition(scene, scope, data, variant):
    with np.load(data / "native_rd_candidate_band" / f"{scene.day}_{scope}_columns.npz") as z:
        assert np.array_equal(z["source"], scene.owner)
        col = z["col"]
    assert np.isfinite(col).all() and np.all((col >= 0) & (col <= 511))
    if variant == "chart":
        return scene
    if variant == "halves":
        group = (col >= 255.5).astype(int)
        bins = 2
    elif variant == "nominal_band":
        group = np.floor((col + 0.5) / 32 - 1.5).astype(int).clip(0, 12)
        bins = 13
        candidates = (np.arange(13) + 2) * 32 - 0.5
        assert np.allclose(abs(col - candidates[group]), abs(col[:, None] - candidates).min(axis=1))
    return replace(scene, owner=scene.owner * bins + group)


def main(project, data):
    inputs, original = bounds.load(project, data)
    checked = json.loads((prior_path / "verification.json").read_bytes())
    results = {}
    for scope, old in inputs.items():
        full = original["pooled"][scope]
        target = (4 * full["ships"] + 4) // 5
        budget = full["integer_extra_budget"]
        result = {}
        for variant in ("chart", "halves", "nominal_band"):
            scenes = [partition(s, scope, data, variant) for s in old]
            cases = []
            for s in scenes:
                states, _ = enumerator.enum_scene(s)
                cases.extend(states)
            integer_lower = enumerator.summarize(enumerator.frontier(cases, "optimal"), target, budget)
            greedy = enumerator.summarize(enumerator.frontier(cases, "greedy"), target, budget)
            mixed = [bounds.solve(scenes, target, explicit) for explicit in (False, True)]
            for method, opt in zip(("all_extras", "explicit_only"), mixed):
                assert opt["equal_feasible_upper_bound"]
                cost = opt["proven_lower"]
                assert integer_lower[method]["minimum_for_at_least_target"] == cost
                assert greedy[method]["minimum_for_at_least_target"] == cost
            assert greedy == integer_lower
            if variant == "chart":
                assert json.loads(json.dumps(greedy)) == checked[scope]["independent_integer_bounds"]["greedy"]
            result[variant] = dict(observed_groups=sum(len(np.unique(s.owner)) for s in scenes),
                                   bounds=integer_lower, milp_replayed=mixed[0]["recovered_greedy_counts"],
                                   optimal_matching_and_greedy_frontiers_agree=True)
        results[scope] = dict(ships=full["ships"], area_km2=full["area_km2"], budget=budget, target=target,
                              candidates=sum(len(s.score) for s in old), partitions=result)
    (HERE / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                      encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    main(args.project, args.data)
