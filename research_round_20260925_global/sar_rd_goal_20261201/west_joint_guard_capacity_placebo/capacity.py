"""Test whether the exact joint RD budget depends on guard feature alignment."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "west_joint_guard_target_budget"
SEEDS = (11, 29, 47)
CHARGED = ("explicit_nonship", "unmatched")
MAX_BUDGET = 3


def score_strata(scores, dates, gate):
    """Match permutation opportunities within date, availability, and score ranges."""
    regimes = defaultdict(list)
    for i, (availability, date, high) in enumerate(zip(
            np.isfinite(scores), dates, scores[:, 0] >= gate, strict=True)):
        regimes[(date, high, tuple(availability))].append(i)
    groups = []
    for key in sorted(regimes):
        indices = np.asarray(regimes[key], dtype=int)
        score = scores[indices, 0]
        quartiles = np.quantile(score, [.25, .5, .75])
        bins = np.searchsorted(quartiles, score, side="right")
        groups.extend(indices[bins == j] for j in np.unique(bins))
    return groups


def permute_triplets(scores, groups, seed):
    """Move finite triplets jointly without modifying their stratum or support."""
    rng = np.random.default_rng(seed)
    moved = scores.copy()
    site_count = 0
    changed_values = 0
    movable_groups = 0
    for group in groups:
        values = scores[group, -3:]
        if len(group) < 2 or not np.isfinite(values).any():
            continue
        sites = rng.permutation(group)
        donors = np.roll(sites, 1)
        if np.any(sites == donors) or not np.array_equal(np.sort(sites), np.sort(donors)):
            raise ValueError("Not a fixed-point-free within-group permutation")
        moved[sites, -3:] = scores[donors, -3:]
        site_count += len(group)
        replacement = moved[group, -3:]
        equal = (values == replacement) | (np.isnan(values) & np.isnan(replacement))
        changed_values += int(np.count_nonzero(~equal.all(axis=1)))
        movable_groups += 1
    np.testing.assert_array_equal(scores[:, :-3], moved[:, :-3])
    np.testing.assert_array_equal(np.isfinite(scores), np.isfinite(moved))
    return moved, {"moved_sites": site_count, "triplets_with_changed_values": changed_values,
                   "moved_groups": movable_groups}


def analyze(api, oracle, scores, roles, dates, graph, gate, positives, confirmed):
    strata = api["laws"](scores, dates, scores[:, 0], gate)
    forced = oracle["forced_sets"](scores, roles, strata, positives, CHARGED)
    costs = api["MinimumBudget"](graph, forced, confirmed).solve(api["TARGET"], "all")
    curve = oracle["shared_curve"](forced, graph, MAX_BUDGET)
    max_matches = curve["matched_by_shared_budget"][MAX_BUDGET]
    if "exact" in costs and (max_matches >= api["TARGET"]) != (costs["exact"] <= MAX_BUDGET):
        raise ValueError("Exact minimum cost disagrees with the exact common-budget solution")
    return {"min_counted_at_132": costs, "matching_by_budget": curve["matched_by_shared_budget"],
            "feasible_positive_rows_at_budget_3": curve["feasible_positive_rows_at_max_budget"],
            "distinct_negative_sets_at_budget_3": curve["distinct_union_size_at_most_budget"]}


def run(project, data):
    api = runpy.run_path(str(BASE / "budget132.py"))
    oracle, scores, roles, dates, edges, gate, locks = api["model_data"](project, data)
    positives = np.flatnonzero(roles == "ship_neighbor")
    confirmed = set(np.flatnonzero(roles == CHARGED[0]))
    graph = edges[positives]
    prior_file = BASE / "results.json"
    prior_results = api["read"](prior_file)
    denominator = prior_results["references"]
    # The sparse graph keeps indices for nonship and uncertain events as empty columns.
    assert len(scores) == 30606 and denominator == 165 and np.unique(graph.indices).size <= denominator
    groups = score_strata(scores, dates, gate)
    true = analyze(api, oracle, scores, roles, dates, graph, gate, positives, confirmed)
    prior = prior_results["scopes"]["all_pool"]["add_all_guard_axes"]
    assert true["matching_by_budget"] == prior["shared_budget_0_to_3"]["all_counted"]
    assert true["min_counted_at_132"]["exact"] == prior["costs"]["all_counted"]["exact"]
    print("true", true, flush=True)
    controls = {}
    for seed in SEEDS:
        placebo, receipt = permute_triplets(scores, groups, seed)
        report = analyze(api, oracle, placebo, roles, dates, graph, gate, positives, confirmed)
        controls[str(seed)] = {**report, "permutation": receipt}
        print(seed, controls[str(seed)], flush=True)
    return {"area_km2": prior_results["area_km2"], "candidates": len(scores), "reference_ships": denominator,
            "reachable_reference_columns": int(np.unique(graph.indices).size),
            "permutation_groups": len(groups), "three_fixed_seeds": list(SEEDS), "true": true,
            "controls": controls, "formal_confirmation_scored": False,
            "prior_results_sha256": api["digest"](prior_file),
            "protocol_sha256": api["digest"](HERE / "PROTOCOL_ZH.md"),
            "july_lock_sha256": {name: api["digest"](path) for name, path in locks.items()}}


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    payload = (json.dumps(run(args.project, args.data), allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    output = HERE / "results.json"
    if args.verify:
        if output.read_bytes() != payload:
            raise ValueError("Independent aggregate does not match")
        receipt = {"byte_exact_results_sha256": sha256(payload).hexdigest()}
        (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    else:
        with output.open("xb") as stream:
            stream.write(payload)
