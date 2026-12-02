"""Bound any fixed-bank thresholding policy whose scores lie between two seed scores."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"candidate_background_control"))
from fit_and_score import LATER, xyz, evaluate_heads as evaluator

SCOPE = {"full_supported":"full", "external_supported":"sub"}


def associations(calls, refs, aff, inverse):
    points = np.stack([p for _, p, _ in xyz(calls, inverse, aff)])
    roles = np.array([kind for kind,_ in refs])
    position = np.stack([q for _,q in refs])
    tree = cKDTree(position)
    adj = tree.query_ball_point(points,200.)
    positive = []
    unambiguous_negative = np.zeros(len(calls),bool)
    benchmark_extra = np.zeros(len(calls),bool)
    for i, reachable in enumerate(adj):
        kind = roles[reachable]
        has_ship = np.any(kind=="ship")
        positive.append([j for j in reachable if roles[j]=="ship"])
        benchmark_extra[i] = not has_ship and not np.any(kind=="uncertain")
        unambiguous_negative[i] = benchmark_extra[i] and np.any(kind=="nonship")
    # The old independent matcher also checks the 75 m cross-crop merge behavior.
    marks = evaluator.mark(calls,refs,aff,inverse)
    assert all(row[1] == "explicit_nonship" for row,s in zip(marks,unambiguous_negative) if s)
    assert all(row[1] in ("explicit_nonship","unmatched") for row,s in zip(marks,benchmark_extra) if s)
    return positive, unambiguous_negative, benchmark_extra


def retrieve(data,day,regions,aff,inverse):
    found={}
    with np.load(data/"polar_envelope_gate"/f"features_{day}.npz",allow_pickle=False) as bank:
        for scope,short in SCOPE.items():
            events,area=regions[scope]
            calls, seeds, support = [bank[short+"_"+k] for k in ("calls","seed_logits","valid")]
            assert len(calls)==len(seeds)==len(support) and seeds.shape[1]==2
            assert np.array_equal(calls[:,0],seeds.astype("f4").mean(axis=1))
            lower=np.minimum(seeds.min(axis=1),calls[:,0]).astype(float)
            upper=np.maximum(seeds.max(axis=1),calls[:,0]).astype(float)
            positive,explicit,extra=associations(calls,events,aff,inverse)
            packed=dict(events=Counter(k for k,_ in events),area=area,
                        sites=len(events),position=positive,explicit=explicit,extra=extra)
            # Strict version applies the actual detector's no-window fallback.
            fixed_lower=np.where(support,lower,calls[:,0])
            fixed_upper=np.where(support,upper,calls[:,0])
            packed["fallback"]=(fixed_lower,fixed_upper)
            packed["all_may_change"]=(lower,upper)
            packed["support"]=int(support.sum())
            found[scope]=packed
    return found


def max_assign(indices, adjacency, sites):
    rows=[]; columns=[]
    for i,j in enumerate(indices):
        possible=adjacency[j]
        rows.extend([i]*len(possible))
        columns.extend(possible)
    graph=csr_matrix((np.ones(len(rows),dtype=np.int8),(rows,columns)),
                     shape=(len(indices),sites))
    result=maximum_bipartite_matching(graph,perm_type="column")
    return int(np.count_nonzero(result>=0)),len(set(columns)),len(rows)


def cap(by_day,field,shape,budget):
    imposed = np.concatenate([v[shape][0][v[field]] for v in by_day.values()])
    assert len(imposed)>budget
    # The rule admits equal scores. At the next score up, the threshold can no longer
    # compel budget+1 alarms whose lower bounds are large.
    floor=float(np.sort(imposed)[::-1][budget])
    table = {}
    for day,v in by_day.items():
        lower,upper=v[shape]
        possible=np.flatnonzero(upper>floor)
        forced_at_boundary=int(np.count_nonzero(v[field]&(lower>=floor)))
        matches, ships, edges=max_assign(possible,v["position"],v["sites"])
        table[day]=dict(potential_all_alarms=len(possible),reference_ships_with_a_possible_candidate=ships,
            maximum_one_to_one_ship_matches=matches,candidate_ship_edges=edges,
            guaranteed_extra_if_threshold_at_boundary=forced_at_boundary)
    assert sum(v["guaranteed_extra_if_threshold_at_boundary"] for v in table.values())>budget
    summary=sum(x["maximum_one_to_one_ship_matches"] for x in table.values())
    return dict(threshold_must_strictly_exceed=floor,by_day=table,potential_matches_upper_bound=summary,
                num_certain_negative_candidates=len(imposed))


def run(data):
    evaluator.scan.geolibs()
    grouped = {k:{} for k in SCOPE}
    for day in LATER:
        regions,aff,inv = evaluator.reference_sets(day,data)
        for k,v in retrieve(data,day,regions,aff,inv).items():
            grouped[k][day]=v
    results = {}
    for scope,days in grouped.items():
        n=sum(v["events"]["ship"] for v in days.values())
        area=sum(v["area"] for v in days.values())
        budget=int(area//1000)
        row=dict(ships=n,area_km2=area,area_integer_budget=budget,
                 required_ship_matches=(4*n+4)//5)
        row["window_supported_by_day"]={k:v["support"] for k,v in days.items()}
        for own in ("fallback","all_may_change"):
            row[own]={k:cap(days,k,own,budget) for k in ("explicit","extra")}
        results[scope]=row
    (HERE/"bounds.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    run(p.parse_args().data)
