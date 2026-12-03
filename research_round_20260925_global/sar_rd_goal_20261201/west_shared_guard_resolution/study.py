"""Find how shared dates, tied scores and individual guard axes affect the achievable budget."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
REGISTERED = PUBLIC / "west_joint_guard_target_budget"
SINGLES = PUBLIC / "west_sync_guard_budget_closure"
AXES = ("power_ratio", "shifted_guard", "synchronous_guard")
TARGET = 132
BUDGET = 3


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value,f,allow_nan=False,indent=2,sort_keys=True)
        f.write("\n")


def quantize(scores, bins):
    result = scores.copy()
    for k in range(scores.shape[1]):
        x = scores[:,k]
        valid = np.isfinite(x)
        if not valid.any():
            continue
        cuts = np.quantile(x[valid], np.arange(1,bins)/bins)
        result[valid,k] = np.searchsorted(cuts,x[valid],side="right")
    return result


def strata(scores, dates, gate, common):
    high = scores[:,0] >= gate
    if common:
        return [(tuple(mask), bool(flag)) for mask, flag in zip(np.isfinite(scores),high,strict=True)]
    return [(tuple(mask),bool(flag),day) for mask,flag,day in zip(np.isfinite(scores),high,dates,strict=True)]


def analyze(oracle, solver_class, graph, roles, positives, raw, transformed, dates, gate, common):
    groups = strata(raw, dates, gate, common)
    charged = ("explicit_nonship", "unmatched")
    needed = oracle["forced_sets"](transformed,roles,groups,positives,charged)
    curve = oracle["shared_curve"](needed,graph,BUDGET)
    solver = solver_class(graph,needed,set(np.flatnonzero(roles=="explicit_nonship")))
    proposed = solver.solve(TARGET,"all")
    if "exact" in proposed:
        assert (proposed["exact"]<=BUDGET)==(curve["matched_by_shared_budget"][BUDGET]>=TARGET)
    return {"budget_0_to_3":curve,"minimum_for_132":proposed,"geometry_ceiling":solver.matching_ceiling},needed


def key(axes):
    return "+".join(AXES[idx] for idx in axes) or "existing_axes"


def run(project, data):
    main = runpy.run_path(str(REGISTERED/"budget132.py"))
    oracle, x, labels, dp, edges, gate, locks = main["model_data"](project,data)
    positive = np.flatnonzero(labels=="ship_neighbor")
    graph = edges[positive]
    registered = read(REGISTERED / "results.json")
    # Graph columns include nonship and uncertain records. Only ships have matching edges.
    reference_count = registered["references"]
    geometric_ceiling = int(np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0))
    assert x.shape[0] == edges.shape[0] == 30_606, (x.shape, edges.shape)
    assert edges.shape[1] >= reference_count == 165 and geometric_ceiling == 153, (edges.shape, geometric_ceiling)
    solver_class = main["MinimumBudget"]
    existing = tuple(range(x.shape[1]-3))
    variants = {}
    force_joint = None
    for n in range(4):
        for axes in combinations(range(3),n):
            cols = existing + tuple(x.shape[1]-3+i for i in axes)
            chosen = x[:,cols]
            tag = key(axes)
            value, needed = analyze(oracle,solver_class,graph,labels,positive,chosen,chosen,dp,gate,False)
            variants[tag] = value
            if n==3:
                force_joint = needed
            print(tag, value["budget_0_to_3"]["matched_by_shared_budget"],
                  value["minimum_for_132"], flush=True)
    old = registered["scopes"]["all_pool"]
    for candidate, previous in (("existing_axes","conditional_axes_baseline"),
                                ("synchronous_guard","add_synchronous"),
                                (key(range(3)),"add_all_guard_axes")):
        registry=old[previous]
        assert variants[candidate]["budget_0_to_3"]["matched_by_shared_budget"]==registry["shared_budget_0_to_3"]["all_counted"]
        if "exact" in registry["costs"]["all_counted"]:
            assert variants[candidate]["minimum_for_132"]["exact"]==registry["costs"]["all_counted"]["exact"]
    prior=read(SINGLES/"results.json")["all_pool"]["matched"]
    for arm, reference in zip(AXES,("with_magnitude_only","with_shifted_guard","with_synchronous_guard"),strict=True):
        expected=prior[reference]["confirmed_plus_unmatched"]
        assert variants[arm]["budget_0_to_3"]["matched_by_shared_budget"]==expected
    for n in range(3):
        for axes in combinations(range(3),n):
            a=variants[key(axes)]["budget_0_to_3"]["matched_by_shared_budget"]
            for new in set(range(3))-set(axes):
                b=variants[key(sorted(axes+(new,)))]["budget_0_to_3"]["matched_by_shared_budget"]
                assert all(u<=v for u,v in zip(a,b,strict=True))

    compare={}
    previous=force_joint
    for name, normalized in (("float_scores", x),("64_percentile_bins", quantize(x,64)),
                             ("16_percentile_bins", quantize(x,16))):
        value, forced=analyze(oracle,solver_class,graph,labels,positive,x,normalized,dp,gate,True)
        assert all(a <= b for a,b in zip(previous,forced,strict=True))
        previous=forced
        compare[name]=value
        print("common", name, value["budget_0_to_3"]["matched_by_shared_budget"],
              value["minimum_for_132"], flush=True)
    return dict(scope=dict(area_km2=3207.8956, references=reference_count, candidates=30_606, association_radius_m=200,
                           source_reference_rows=edges.shape[1], geometric_ceiling=geometric_ceiling,
                           target=TARGET,budget=BUDGET, formal_confirmation_scored=False),
        protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"), score_code_sha256=digest(HERE/"study.py"),
        reproduced_prior=digest(REGISTERED/"results.json"),
        fit_registration_sha256={k:digest(v) for k,v in locks.items()},
        day_specific_feature_subsets=variants, common_across_days=compare)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a new result output")
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    result = run(args.project,args.data)
    write(args.output,result)


if __name__=="__main__":
    main()
