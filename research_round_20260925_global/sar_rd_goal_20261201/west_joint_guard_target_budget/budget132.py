"""Minimum shared false-alarm charge for 132 matches in the existing West pool."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
TARGET = 132
BASE = PUBLIC / "west_score_conditional_budget_closure"
GUARD = PUBLIC / "west_short_vh_guard_iq_prediction"
GUARD_BOUND = PUBLIC / "west_sync_guard_budget_closure"
CONDITIONAL = PUBLIC / "west_score_conditional_normalization"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class MinimumBudget:
    """Minimize the cost of a common forced set while retaining a matching."""

    def __init__(self, graph, forced, confirmed):
        self.graph = graph
        self.forced = tuple(forced)
        self.confirmed = set(confirmed)
        row_edge, ref_edge = graph.nonzero()
        self.row_edge, self.ref_edge = row_edge, ref_edge
        self.edge_indices = tuple(np.flatnonzero(row_edge == p) for p in range(graph.shape[0]))
        membership = defaultdict(list)
        for p, required in enumerate(forced):
            for false in sorted(required):
                membership[false].append(p)
        grouped = defaultdict(lambda: [0, 0])
        for i, attached in membership.items():
            grouped[tuple(attached)][int(i not in self.confirmed)] += 1
        self.groups = tuple((attached, *grouped[attached]) for attached in sorted(grouped))
        self.matching_ceiling = int(np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0))

    def solve(self, target, charge, confirmed_cap=None):
        if target > self.matching_ceiling:
            return {"status": "infeasible", "reason": "geometry"}
        assert charge in ("confirmed", "all", "unmatched")
        groups = tuple(g for g in self.groups if charge != "confirmed" or g[1] > 0)
        ne = len(self.row_edge)
        total = ne + len(groups)
        weight = np.zeros(total)
        confirm = np.zeros(total)
        row, col, value, lower, upper = [], [], [], [], []

        def constrain(ids, coeff, lo, hi):
            row.extend([len(lower)] * len(ids))
            col.extend(ids)
            value.extend(coeff)
            lower.append(lo)
            upper.append(hi)

        def at_most_one(ids):
            if len(ids) > 1:
                constrain(ids, [1] * len(ids), -np.inf, 1)

        for ids in self.edge_indices:
            at_most_one(ids)
        for ref in np.unique(self.ref_edge):
            at_most_one(np.flatnonzero(self.ref_edge == ref))
        constrain(np.arange(ne), np.ones(ne), target, target)
        for index, (attached, known, unknown) in enumerate(groups, start=ne):
            confirm[index] = known
            weight[index] = {"confirmed": known, "unmatched": unknown, "all": known + unknown}[charge]
            for p in attached:
                ids = self.edge_indices[p].tolist()
                constrain(ids + [index], [1] * len(ids) + [-1], -np.inf, 0)
        if confirmed_cap is not None:
            activated = np.flatnonzero(confirm)
            constrain(activated, confirm[activated], -np.inf, confirmed_cap)
        matrix = coo_matrix((value, (row, col)), shape=(len(lower), total)).tocsc()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads",
                                    category=RuntimeWarning)
            solution = milp(weight, integrality=np.ones(total), bounds=Bounds(np.zeros(total), np.ones(total)),
                            constraints=LinearConstraint(matrix, lower, upper),
                            options={"mip_rel_gap": 0.0, "time_limit": 20., "threads": 1})
        if solution.status == 2:
            return {"status": "infeasible", "reason": "counted_constraint"}
        if solution.status not in (0, 1):
            raise RuntimeError(solution.message)
        dual = getattr(solution, "mip_dual_bound", None)
        lo = max(0, ceil(dual - 1e-7)) if dual is not None and np.isfinite(dual) else 0
        found = {"status": "optimal" if solution.status == 0 else "time_limit",
                 "lower_bound": lo}
        if solution.x is not None:
            matches = np.flatnonzero(solution.x[:ne] > .5)
            selected = self.row_edge[matches]
            assert len(matches) == len(set(selected)) == len(set(self.ref_edge[matches])) == target
            forced = set.union(set(), *(self.forced[p] for p in selected))
            known, unknown = len(forced & self.confirmed), len(forced - self.confirmed)
            cost = {"confirmed": known, "unmatched": unknown, "all": known + unknown}[charge]
            assert abs(solution.fun - cost) < 1e-5
            assert confirmed_cap is None or known <= confirmed_cap
            found["upper_bound"] = cost
            found["witness_roles"] = {"confirmed_nonships": known, "unmatched": unknown}
            assert found["upper_bound"] >= lo
            if solution.status == 0 or cost == lo:
                found["exact"] = cost
        return found


def laws(coeff, days, score_origin, gate):
    parts = np.where(score_origin >= gate, "high", "low") if gate is not None else np.repeat("", len(days))
    return [tuple(visible) + (d, part) for visible, d, part
            in zip(np.isfinite(coeff), days, parts, strict=True)]


def model_data(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    source = runpy.run_path(str(BASE / "condition_closure.py"))
    sys.path.insert(0, str(source["CLOSURE"]))
    closure = runpy.run_path(str(source["CLOSURE"] / "replay.py"))
    condition = runpy.run_path(str(CONDITIONAL / "condition.py"))
    guard = runpy.run_path(str(GUARD / "guard_iq.py"))
    r, cfar, short = closure["registered_code"](project)
    cnn, cnn_fit = short.fit(r, project, data)
    cond, _, pooled, _, cond_fit = condition["fit"](r.engine, project, data)
    head, guard_fit = guard["fit"](r, project, data)
    locks = {"short_CNN": source["SHORT_LOCK"], "conditional": source["COND_LOCK"],
             "guard": GUARD / "lock.json"}
    assert cnn_fit == read(locks["short_CNN"])["fit"]
    assert cond_fit == read(locks["conditional"])["training"]
    assert guard_fit == read(locks["guard"])["training"]
    sign = np.sign([model.coef_[0, 1] for _, model in head])
    assert tuple(sign) == (-1., -1., 1.)
    print("Reconstructed all three July fit receipts", flush=True)
    late = {day: short.make_frames(r, cfar, project, data, day, ("full",), cnn)["full"]
            for day in condition["LATE"]}
    base, roles, days, edges = closure["detect_roles"](
        r, late, "full", cfar, data, only_high=False, include_legacy=True)
    additional = []
    for day, (_, calls, _) in late.items():
        matrix = condition["load_matrix"](r.engine, data, project, day, "full")
        np.testing.assert_array_equal(matrix.calls, calls)
        design = condition["designs"](matrix, condition["describe"](matrix), pooled)
        fitted = np.full((len(calls), len(source["NEW_AXES"])), np.nan)
        for i, arm in enumerate(source["NEW_AXES"]):
            fitted[matrix.valid, i] = cond[arm].decision_function(design[arm][matrix.valid])
        raw_guard = guard["measure"](r, project, data, day, calls)
        additional.append(np.column_stack((fitted, raw_guard * sign)))
    return closure, np.column_stack((base, np.vstack(additional))), roles, np.asarray(days), edges, r.CUT, locks


def analyze(oracle, scores, roles, dates, edges, high_gate, references):
    positive = np.flatnonzero(roles == "ship_neighbor")
    confirmed = set(np.flatnonzero(roles == "explicit_nonship"))
    graph = edges[positive]
    base = tuple(range(scores.shape[1] - 3))
    families = {
        "conditional_axes_baseline": base,
        "add_synchronous": base + (scores.shape[1] - 1,),
        "add_all_guard_axes": tuple(range(scores.shape[1])),
    }
    reports = {}
    for key, columns in families.items():
        v = scores[:, columns]
        strata = laws(v, dates, scores[:, 0], high_gate)
        forced = oracle["forced_sets"](v, roles, strata, positive, ("explicit_nonship", "unmatched"))
        solver = MinimumBudget(graph, forced, confirmed)
        costs = {
            "confirmed_only": solver.solve(TARGET, "confirmed"),
            "all_counted": solver.solve(TARGET, "all"),
            "all_counted_at_most_3_confirmed": solver.solve(TARGET, "all", confirmed_cap=3),
            "unmatched_at_most_3_confirmed": solver.solve(TARGET, "unmatched", confirmed_cap=3),
        }
        boundary = costs["all_counted_at_most_3_confirmed"]
        relief = {}
        for name, limit in (("lower", "lower_bound"), ("upper", "upper_bound"), ("exact", "exact")):
            if limit in boundary:
                relief[name] = max(0, boundary[limit] - 3)
        fits = {"confirmed_only": ("explicit_nonship",), "all_counted": ("explicit_nonship", "unmatched")}
        before = {}
        for label, include in fits.items():
            limited = forced if label == "all_counted" else [row & confirmed for row in forced]
            budget = oracle["shared_curve"](limited, graph, 3)["matched_by_shared_budget"]
            bound = costs[label]
            if "exact" in bound:
                assert (budget[3] >= TARGET) == (bound["exact"] <= 3)
            if key in references:
                assert budget == references[key][label]
            before[label] = budget
        reports[key] = {"costs": costs, "needed_unmatched_relief_at_most_3_confirmed": relief,
                        "shared_budget_0_to_3": before, "grouped_blockers": len(solver.groups)}
        print(key, solver.matching_ceiling, {k: (v["status"], v.get("exact"), v.get("lower_bound"),
                                                v.get("upper_bound")) for k, v in costs.items()}, flush=True)
    return reports


def run(project, data):
    oracle, scores, roles, dates, edges, gate, locks = model_data(project, data)
    old = read(GUARD_BOUND / "results.json")
    reports = {}
    valid = scores[:, 0] >= gate
    for name, x, names, days, graph, cut in (
            ("all_pool", scores, roles, dates, edges, gate),
            ("original_high_pool", scores[valid], roles[valid], dates[valid], edges[valid], None)):
        reference = old[name]["matched"]
        comparison = {}
        for key, prior in (("conditional_axes_baseline", "registered_condition_pair"),
                           ("add_synchronous", "with_synchronous_guard")):
            comparison[key] = {"confirmed_only": reference[prior]["confirmed_nonships_only"],
                               "all_counted": reference[prior]["confirmed_plus_unmatched"]}
        reports[name] = analyze(oracle, x, names, days, graph, cut, comparison)
    return {"protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"), "target_matches": TARGET,
            "priors_sha256": {name: digest(lock) for name, lock in locks.items()},
            "registered_prior_result_sha256": digest(GUARD_BOUND / "results.json"),
            "area_km2": 3207.8956, "references": 165,
            "release_has_candidate_payload": False, "formal_confirmation_scored": False,
            "scopes": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    payload = (json.dumps(run(args.project, args.data), allow_nan=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path = HERE / "results.json"
    if args.verify:
        assert path.read_bytes() == payload
        receipt = {"byte_exact_results_sha256": digest(path)}
        (HERE / "verification.json").write_bytes((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
    else:
        with path.open("xb") as stream:
            stream.write(payload)
