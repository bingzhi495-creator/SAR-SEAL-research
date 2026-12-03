"""Replay July-locked native-VH vetoes that may lose one or two baseline ship identities."""

import argparse
from hashlib import sha256
from math import ceil, floor
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC/"west_guard_timing_interaction"))
import interaction as prior

BUDGETS = (1, 2)
ARMS = (*prior.MOTIFS, "score_only_same_support")


def inputs(guard, r, cfar, project, data, day, scale, model):
    graph, high, learned = prior.frame(guard, r, cfar, project, data, day, scale, model)
    shared = np.isfinite(learned).all(axis=1)
    assert np.array_equal(shared, np.isfinite(learned).any(axis=1))
    score_risk = np.where(shared, -high[:,0], np.nan)
    return graph, high, np.column_stack((learned, score_risk))


def changes(base, new):
    return {
        day:{"baseline_id_lost":len(base[day]-ids), "fresh_id_matched":len(ids-base[day])}
        for day,ids in new.items()
    }


def calibration(r, f, n, area):
    base_mark = prior.marked(f,0,None)
    base_ids = prior.ships(base_mark)
    reference = {day:len(graph.ship_ids) for day,(graph,_,_) in f.items()}
    assert sum(reference.values())==n
    base = prior.score(r,base_mark,n,area)
    assert [len(base_ids[d]) for d in prior.DAYS[:2]]==[22,49]
    locked = {str(b):{} for b in BUDGETS}
    for i,arm in enumerate(ARMS):
        v = np.concatenate([frame[2][:,i] for frame in f.values()])
        all_cuts = np.unique(v[np.isfinite(v)])
        null = {"cut":None,"calibration_point":base,
                "identities":changes(base_ids,base_ids),
                "baseline_ids_lost":0,"high_candidates_removed":0}
        selected = {b:null for b in BUDGETS}
        keys = {b:(base["breakdown"]["explicit_nonship"],base["fp"],0,0) for b in BUDGETS}
        feasible = {b:0 for b in BUDGETS}
        for cut in all_cuts:
            marks = prior.marked(f,i,float(cut))
            delta = changes(base_ids,prior.ships(marks))
            loss = sum(x["baseline_id_lost"] for x in delta.values())
            if loss > max(BUDGETS):
                continue
            count = sum(len(base_mark[d])-len(marks[d]) for d in f)
            score = prior.score(r,marks,n,area)
            choice = {
                "cut":float(cut),"calibration_point":score,
                "identities":delta,"baseline_ids_lost":loss,"high_candidates_removed":count,
            }
            key = score["breakdown"]["explicit_nonship"],score["fp"],loss,count
            for b in BUDGETS:
                if loss <= b:
                    feasible[b] += 1
                    if key < keys[b]:
                        selected[b],keys[b] = choice,key
        for b in BUDGETS:
            locked[str(b)][arm] = dict(selected[b],admissible_nonempty_thresholds=feasible[b],
                                       measurable_candidate_thresholds=len(all_cuts))
    return {"original_point":base,"daily_references":reference,"gates":locked}


def outcome(r, f, base_ids, marks, n, area, reference):
    total = prior.score(r,marks,n,area)
    ids = prior.ships(marks)
    delta = changes(base_ids,ids)
    per_day = {}
    for day,(graph,high,_) in f.items():
        roles = total["days"][day]
        charged = sum(roles.get(role,0) for role in ("explicit_nonship","unmatched","duplicate"))
        hits = roles["tp"]
        assert hits==len(ids[day])
        per_day[day] = dict(delta[day],reference_ships=reference[day],tp=hits,
                            recall=hits/reference[day],charged=charged,
                            removed_from_raw_high=len(high)-len(marks[day]),roles=roles)
    assert sum(row["charged"] for row in per_day.values())==total["fp"]
    goal = {
        "requires_ships":ceil(.8*n), "allows_charged":floor(area/1000),
        "minimum_precision":.9,
        "area_pass":total["fp"]<=floor(area/1000),
        "recall_pass":total["tp"]>=ceil(.8*n),
        "precision_pass":total["precision"]>=.9,
    }
    goal["simultaneous_pass"] = goal["area_pass"] and goal["recall_pass"] and goal["precision_pass"]
    return {
        "combined":total,"days":per_day,
        "lowest_recall_day":min(f,key=lambda d: per_day[d]["recall"]),
        "highest_charged_day":max(f,key=lambda d: per_day[d]["charged"]),
        "engineering_goal":goal,
    }


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/s) for s in ("tools_local","power_rd_projection","local_rd_input","")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    sys.path.insert(0,str(PUBLIC/"west_short_vh_guard_iq_prediction"))
    import guard_iq as guard

    guard.estimates = lambda samples: prior.observations(samples,guard)
    scale, model, training = prior.fit(guard,r,project,data)
    early = {d:inputs(guard,r,cfar,project,data,d,scale,model) for d in prior.DAYS[:2]}
    n,area = r.engine.EXPECTED_TRAIN_AND_LOCK
    limits = calibration(r,early,n,area)
    lock = {
        "protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        "calibration":limits,"training":training,"late_labels_before_lock":False,
        "formal_confirmation_scored":False,
    }
    r.engine.save(output/"lock.json",lock)
    for budget,arms in limits["gates"].items():
        print("July loss",budget,{name:x["baseline_ids_lost"] for name,x in arms.items()},flush=True)
    late = {d:inputs(guard,r,cfar,project,data,d,scale,model) for d in prior.DAYS[2:]}
    area,n = r.engine.SCOPES["full"]
    reference = {d:len(graph.ship_ids) for d,(graph,_,_) in late.items()}
    assert sum(reference.values())==n
    base_mark = prior.marked(late,0,None)
    base_ids = prior.ships(base_mark)
    base = outcome(r,late,base_ids,base_mark,n,area,reference)
    assert (base["combined"]["tp"],base["combined"]["fp"])==(136,631)
    evaluations = {}
    for budget,gates in limits["gates"].items():
        evaluations[budget] = {
            arm:outcome(r,late,base_ids,prior.marked(late,i,gates[arm]["cut"]),n,area,reference)
            for i,arm in enumerate(ARMS)
        }
    support = {d:{"original_high":len(high),"common_support":int(np.isfinite(vals).all(axis=1).sum())}
               for d,(_,high,vals) in late.items()}
    r.engine.save(output/"results.json",{
        "area_km2":area,"reference_ships":n,"original":base,"budgets":evaluations,"common_support":support,
        "lock_sha256":sha256((output/"lock.json").read_bytes()).hexdigest(),
        "formal_confirmation_scored":False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--output",type=Path,default=HERE)
    args = parser.parse_args()
    assert not args.output.joinpath("lock.json").exists()
    run(args.project,args.data,args.output)

