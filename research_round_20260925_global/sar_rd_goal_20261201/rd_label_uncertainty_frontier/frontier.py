"""Evaluate generous label-uncertainty bounds for existing at-sea ranking banks."""

import argparse
from collections import Counter
from itertools import groupby, product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rd_envelope_ceiling"))
from audit_ceiling import associations, evaluator, max_assign

DATES = ("20200824","20200910")
BANKS = {
    "ordinary": ("dense_identity_heads/{date}_calls.npz","ordinary"),
    "aligned_teacher": ("paired_dense_teacher/{date}_calls.npz","aligned_teacher"),
    "permuted_teacher": ("paired_dense_teacher/{date}_calls.npz","permuted_teacher"),
    "focused_teacher": ("paired_dense_teacher/{date}_calls.npz","focused_teacher"),
    "aligned_rank": ("focused_local_rank_training/{date}_calls.npz","aligned_rank"),
    "local_scale": ("rd_local_scale_rank/{date}_calls.npz","combined"),
    "local_tail": ("rd_area_tail_calibration/{date}_calls.npz","local_tail"),
    "historical": ("older_rd_candidate_replay/both_{date}_full.npz","historical"),
    "paired_shape": ("polar_envelope_gate/{date}_calls.npz","paired_shape"),
    "rotated_shape": ("polar_envelope_gate/{date}_calls.npz","rotated_shape"),
    "hard120": ("candidate_suppression_scale/private/{date}.npz","hard120"),
    "two_radius": ("candidate_suppression_scale/private/{date}.npz","two_radius")
}


class KnownMatching:
    def __init__(self, graph):
        self.graph = graph
        self.hit_by = {}

    def add(self, candidate, visited):
        for ship in self.graph[candidate]:
            if ship in visited:
                continue
            visited.add(ship)
            if ship not in self.hit_by or self.add(self.hit_by[ship],visited):
                self.hit_by[ship] = candidate
                return True
        return False

    def count(self):
        return len(self.hit_by)


def ordered_events(values, day):
    row_count=len(values)
    assert row_count and np.isfinite(values).all()
    assert len(np.unique(values[:,1:],axis=0))==row_count
    assert np.all(values[:-1,0]>=values[1:,0])
    return ((float(v),day,i) for i,v in enumerate(values[:,0]))


def table(points,graphs,refs):
    tracker={k:KnownMatching(graphs[k][0]) for k in points}
    used=Counter()
    false=0
    rows=[(None,0,0,0)]
    events=[p for k,v in points.items() for p in ordered_events(v,k)]
    for s, at in groupby(sorted(events,key=lambda x:-x[0]),key=lambda x:x[0]):
        for _,k,i in at:
            assert i==used[k]
            used[k]+=1
            matches,explicit,_=graphs[k]
            false += int(explicit[i])
            if matches[i]:
                tracker[k].add(i,set())
        n=sum(used.values())
        matched=sum(v.count() for v in tracker.values())
        rows.append((s,n,false,matched))
        if n in (50,100,200,1000,len(events)):
            independent=sum(max_assign(range(used[k]),graphs[k][0],len(refs[k]))[0] for k in points)
            assert matched==independent
    assert sum(used.values())==len(events)
    return rows


def signed_bound(row,ship_count):
    threshold,alarms,known_false,matched=row
    possible=alarms-known_false
    missed=ship_count-matched
    assert possible>=matched and missed>=0
    return dict(threshold=threshold,all_alarms=alarms,unambiguous_explicit_nonship=known_false,
                maximum_known_ships_matched=matched,minimum_known_ships_missed=missed,
                precision_upper=possible/alarms if alarms else None,
                recall_upper=possible/(possible+missed),
                good=possible, p90=alarms>0 and 10*possible>=9*alarms,
                r80=4*missed<=possible)


def min_identity_edits(row,ship_count,max_extra):
    _,alarms,false,match=row
    edits=max(0,false-max_extra,false-alarms//10,4*(ship_count-match)-(alarms-false))
    return edits if alarms and edits<=false else None


def selections(rows,ship_count,budget,allow_edits):
    best_area=best_p90=None
    first_joint_precision_recall=None
    fewest_edits=None
    for row in rows:
        v = signed_bound(row,ship_count)
        n,vf = v["all_alarms"],v["unambiguous_explicit_nonship"]
        if vf<=budget and (best_area is None or v["recall_upper"]>best_area["recall_upper"]):
            best_area=v
        if vf<=budget and v["p90"] and (best_p90 is None or v["recall_upper"]>best_p90["recall_upper"]):
            best_p90=v
        if v["p90"] and v["r80"]:
            if first_joint_precision_recall is None or vf<first_joint_precision_recall["unambiguous_explicit_nonship"]:
                first_joint_precision_recall=v
        if allow_edits:
            edit=min_identity_edits(row,ship_count,budget)
            if edit is not None and (fewest_edits is None or edit<fewest_edits["minimum_report_identity_edits"]):
                fewest_edits={**v,"minimum_report_identity_edits":edit}
    return dict(greatest_recall_upper_at_area_budget=best_area,
                greatest_recall_upper_at_area_and_p90=best_p90,
                least_known_nonship_for_optimistic_p90_r80=first_joint_precision_recall,
                least_identity_edits_for_joint=fewest_edits)


def merge_days(curves,budget):
    choices={}
    for day,rows in curves.items():
        best={}
        for threshold,alarms,false,match in rows:
            if false>budget:
                break
            best[false]=(threshold,alarms,false,match)
        choices[day]=list(best.values())
    return [(dict(zip(DATES,[a[0],b[0]])),a[1]+b[1],a[2]+b[2],a[3]+b[3])
            for a,b in product(*(choices[k] for k in DATES)) if a[2]+b[2]<=budget]


def check_points(selections_to_verify,points,graphs,refs):
    checks=0
    for values in selections_to_verify.values():
        for endpoint in values.values():
            if endpoint is None:
                continue
            threshold=endpoint["threshold"]
            observed=Counter()
            for day,model in points.items():
                degree=threshold[day] if isinstance(threshold,dict) else threshold
                use=np.flatnonzero(model[:,0]>=degree) if degree is not None else np.empty(0,dtype=int)
                adjacency,explicit,_=graphs[day]
                observed["all_alarms"]+=len(use)
                observed["unambiguous_explicit_nonship"]+=int(explicit[use].sum())
                observed["maximum_known_ships_matched"]+=max_assign(use,adjacency,len(refs[day]))[0]
            assert all(endpoint[key]==n for key,n in observed.items())
            checks+=1
    return checks


def audit(data):
    evaluator.scan.geolibs()
    refs,geo,area = {},{},0.
    for day in DATES:
        domains,aff,inv=evaluator.reference_sets(day,data)
        refs[day],extent=domains["full_supported"]
        geo[day]=(aff,inv)
        area+=extent
    ships=sum(sum(k=="ship" for k,_ in v) for v in refs.values())
    assert ships==165 and abs(area-3207.8956)<1e-8
    budget=int(area//1000)
    results={}
    for head,(path,key) in BANKS.items():
        points,graphs={},{}
        for day in DATES:
            with np.load(data/path.format(date=day),allow_pickle=False) as z:
                points[day]=z[key]
            graphs[day]=associations(points[day],refs[day],*geo[day])
        comprehensive=table(points,graphs,refs)
        by_day={k:table({k:points[k]},graphs,refs) for k in DATES}
        pairs=merge_days(by_day,budget)
        prepared=dict(common_threshold=selections(comprehensive,ships,budget,True),
                      relaxed_two_thresholds=selections(pairs,ships,budget,False))
        checked=check_points(prepared,points,graphs,refs)
        results[head]=dict(candidates_by_day={k:len(v) for k,v in points.items()},
            total_explicit_nonship_candidates=sum(int(v[1].sum()) for v in graphs.values()),
            maximum_known_matches_at_full_pool=comprehensive[-1][-1],
            **prepared, all_common_thresholds=len(comprehensive)-1,
            paired_area_admissible_thresholds=len(pairs), independently_matched_endpoints=checked)
        print(head,results[head]["common_threshold"]["greatest_recall_upper_at_area_budget"],flush=True)
    name=HERE/"results.json"
    out=dict(benchmark_ship_references=ships,effective_area_km2=area,explicit_false_budget=budget,
             two_development_dates=list(DATES),formal_confirmation="unscored",
             model_fitting=False,results=results)
    name.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    audit(parser.parse_args().data)
