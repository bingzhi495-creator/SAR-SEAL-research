"""Freeze early error controls and evaluate unchanged West Africa candidate sets."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from inputs import HERE, PUBLIC, EARLY, audit, references, checked_arrays, vectors, sphere
from models import ARMS, fit

sys.path.insert(0,str(PUBLIC/"west_seed_consensus"))
import score as earlier_score
sys.path.insert(0,str(PUBLIC/"west_budget_recovery"))
from replay import SCOPES, scene_for, turnover
from replay import snapshot as track_alerts
sys.path.insert(0,str(PUBLIC))
from focused_teacher_hard_pairs.study import group_pairs

MAIN = .5
GRID = (0.,.125,.25,.5,.75,1.,1.5)
MODES = ("cal_best_f1","cal_strict","cal_recall80")
RAW = -2.3752784729003906
STRICT = -.6399296522140503
EXPECTED_TRAIN_AND_LOCK = (88, 1230.6768)


def save(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")


def original(data, day, scope):
    suffix = "" if scope=="full" else "_sub"
    p = audit.ordinary(data/"paired_dense_teacher"/f"{day}{suffix}_calls.npz")
    with np.load(p,allow_pickle=False) as a:
        return a["ordinary"]


def inputs(data,day,scope,heads):
    calls,values,ok = checked_arrays(data,day,scope)
    np.testing.assert_array_equal(calls,original(data,day,scope))
    scores = {}
    for key,head in heads.items():
        penalties = np.zeros(len(calls))
        measured = vectors(calls[ok],values[ok],head.mode)
        vessel, present, identity = head.apply(measured) if len(measured) else (np.empty(0),)*3
        penalties[ok] = 1.-vessel
        scores[key] = penalties,vessel,present,identity
    return calls,ok,scores


def changed(calls, penalty, width):
    a = calls.copy()
    a[:,0] -= penalty*width
    assert (a[:,0]<=calls[:,0]).all()
    assert np.array_equal(a[penalty==0],calls[penalty==0])
    return a


def shape_report(rows,n,area,cut=None):
    range_stats = earlier_score.summarize(rows,n,area)
    by_lock = {mode: earlier_score.snapshot(rows,range_stats[mode],n,area) for mode in MODES}
    baseline = earlier_score.snapshot(rows,cut,n,area) if cut is not None else None
    return by_lock, baseline


def merge(rows_by_day, ships, area, width):
    stats = earlier_score.snapshot(rows_by_day,RAW,ships,area)
    return dict(width=width, tp=stats["tp"], fp=stats["fp"],
                breakdown=stats["breakdown"])


def calibrate(data,project,path,common_only=False):
    _, area = EXPECTED_TRAIN_AND_LOCK
    heads,training = fit(data,project)
    sys.path.insert(0,str(project))
    from score_ground import mark_scene

    shapes, observations = {}, {}
    for day in EARLY:
        refs, grid = references(project,data,day)
        calls,ok,obs = inputs(data,day,"full",heads)
        loc = sphere(calls,grid)
        shapes[day] = (refs,loc)
        observations[day] = (calls,obs,ok)
    n = sum(sum(k=="ship" for k,_ in rr) for rr,_ in shapes.values())
    assert n == EXPECTED_TRAIN_AND_LOCK[0]

    def all_marks(method=None,width=0.):
        marks = {}
        for day in EARLY:
            refs,loc = shapes[day]
            calls,obs,_ = observations[day]
            vals = calls[:,0] if method is None else changed(calls,obs[method][0],width)[:,0]
            marks[day], merged = mark_scene(refs, [(float(s),p,0) for s,p in zip(vals,loc,strict=True)])
            assert len(marks[day]) == len(calls) and not merged
        return marks

    baseline = all_marks()
    plain_locks,_ = shape_report(baseline,n,area)
    expected = audit.read(PUBLIC/"dense_polar_channels/calibration.json")["aligned"]["locked"]
    for k,result in plain_locks.items():
        assert result["threshold"]==expected[k]["threshold"] and result["breakdown"]==expected[k]["breakdown"]
    result = {}
    for method in heads:
        passed = {}
        conservative = {}
        bank = {}
        for width in ((MAIN,) if common_only else GRID):
            marks = all_marks(method,width)
            bank[width] = marks
            passed[width] = merge(marks,n,area,width)
            point = earlier_score.snapshot(marks,RAW,n,area,conservative=True)
            conservative[width] = dict(width=width,tp=point["tp"],fp=point["fp"])
        choose = lambda m: min((v for v in m.values() if v["tp"]>=71),key=lambda x:(x["fp"],-x["tp"],x["width"]))["width"]
        best, robust = (MAIN,MAIN) if common_only else (choose(passed), choose(conservative))
        fitted,_ = shape_report(bank[best],n,area)
        tightened = earlier_score.summarize(bank[best],n,area,conservative=True)
        result[method] = dict(width=best, width_if_ignored_counted=robust,
                              early_amplitudes=list(passed.values()), own_working_points=fitted,
                              strict_cutoff_if_ignored_counted=tightened["cal_strict"],
                              recall_cutoff_if_ignored_counted=tightened["cal_recall80"])
    counts = {day: dict(Counter(k for k,_ in rows[0])) for day,rows in shapes.items()}
    if common_only:
        save(path,dict(role="same fixed amplitude, separately calibrated before this replay",
                       analysis_order="secondary early calibration after original-threshold historical replay",
                       amplitude=MAIN, early_training_record=training,
                       thresholds={key:v["own_working_points"] for key,v in result.items()},
                       arithmetic_sensitivity={key:dict(strict=v["strict_cutoff_if_ignored_counted"],
                                                        recall=v["recall_cutoff_if_ignored_counted"])
                                               for key,v in result.items()}, early_ships=n, area_km2=area,
                       formal_confirmation_scored=False))
        return
    save(path,dict(early_ships=n,area_km2=area,baseline_operating_vectors_exact=True,
                   rebuilt_reference_roles=counts, training=training, locks=result,
                   input_coverage={day:int(row[2].sum()) for day,row in observations.items()},
                   unused_later_reference_before_lock=True,formal_confirmation_scored=False))


def hard_known(scene, calls, allowed, readouts):
    idx, ship, used = [], [], set()
    for i,(near,other) in enumerate(scene.neighbors):
        if not allowed[i] or calls[i,0]<RAW:
            continue
        choices = [j for j,p in enumerate(scene.events)
                   if np.sum((scene.positions[i]-p[1])**2)<=200.**2]
        if len(choices)==1:
            j=choices[0]
            role = scene.events[j][0]
            if j not in used and role in ("ship","nonship"):
                idx.append(i)
                ship.append(role=="ship")
                used.add(j)
    y = np.asarray(ship,bool)
    indexes = np.searchsorted(np.flatnonzero(allowed),idx)
    vessel, nonship = group_pairs(calls[idx,0],y,np.ones(len(y),bool),.15)
    auc, matched = {}, {}
    for k,(_,p,obj,ident) in readouts.items():
        metrics = (("ship_score",p),("object_score",obj),("conditional_ship",ident))
        auc[k] = {name:float(roc_auc_score(y,v[indexes])) if y.any() and (~y).any() else None
                  for name,v in metrics}
        matched[k] = {name:dict(wins=int((v[indexes[vessel]]>v[indexes[nonship]]).sum()),
                               ties=int((v[indexes[vessel]]==v[indexes[nonship]]).sum()))
                      for name,v in metrics}
    return dict(ship=int(y.sum()),nonship=int((~y).sum()),auc_on_same_truth_objects=auc,
                same_date_one_to_one_pairs_at_rd_gap_015=len(vessel),matched_pairs=matched)


def compiled_methods(cfg):
    plan = {"original": (None,0.)}
    for name,params in cfg["locks"].items():
        plan[f"{name}_common_amplitude"] = (name,MAIN)
        plan[f"{name}_early_amplitude"] = (name,params["width"])
    return plan


def replay(data,project,lock_path,output,common_lock=None):
    fixed = audit.ordinary(lock_path).read_bytes()
    cfg = json.loads(fixed)
    assert cfg["unused_later_reference_before_lock"] and cfg["baseline_operating_vectors_exact"]
    heads,fit_record = fit(data,project)
    assert fit_record == cfg["training"]
    expected = audit.read(PUBLIC/"rd_area_tail_calibration/pooled.json")
    plan = compiled_methods(cfg)
    extra = audit.read(common_lock) if common_lock else None
    if extra:
        assert extra["amplitude"] == MAIN and extra["early_training_record"] == fit_record
    output_scopes = {}
    for scope,(area,ships) in SCOPES.items():
        observations, by_method = {}, {name:{} for name in plan}
        identity = {}
        scenes, tagged = {}, {name:{} for name in plan}
        for day in audit.DAYS:
            origin = audit.origin(data,day,original(data,day,"full"))
            targets = audit.references(project,data,day,origin)[scope]
            calls,ready,signals = inputs(data,day,scope,heads)
            scene = scene_for(calls,targets,origin)
            scenes[day] = scene
            identity[day] = hard_known(scene,calls,ready,signals)
            at_old_cut = [item for item in scene.mark(calls) if item[0]>=RAW]
            observations[day] = dict(candidates=len(calls), measured=int(ready.sum()),
                                     current_reference_roles=dict(Counter(k for k,_ in targets)),
                                     original_cut_supported_roles=dict(Counter(k for _,k,_,i in at_old_cut if ready[i])),
                                     original_cut_unsupported_roles=dict(Counter(k for _,k,_,i in at_old_cut if not ready[i])))
            for key,(arm,width) in plan.items():
                a = calls if arm is None else changed(calls,signals[arm][0],width)
                tagged[key][day] = scene.mark(a)
                by_method[key][day] = [pair[:2] for pair in tagged[key][day]]
        assert sum(s["current_reference_roles"]["ship"] for s in observations.values())==ships
        checks = {}
        _, raw_hits = track_alerts(tagged["original"],scenes,RAW)
        for key,obs in by_method.items():
            cuts = earlier_score.summarize(obs,ships,area)
            historical = {name:earlier_score.snapshot(obs,cuts[name],ships,area)
                          for name in ("cal_recall80","area","area_precision90")}
            source = {}
            if key.endswith("_early_amplitude"):
                source = cfg["locks"][plan[key][0]]["own_working_points"]
            elif extra and key.endswith("_common_amplitude"):
                source = extra["thresholds"][plan[key][0]]
            locks = {m:earlier_score.snapshot(obs,v["threshold"] if v else None,ships,area)
                     for m,v in source.items()}
            shared = {k:earlier_score.snapshot(obs,t,ships,area) for k,t in (("high_recall",RAW),("strict",STRICT))}
            if key=="original":
                e=expected[audit.SCOPES[scope]]["models"]["ordinary"]
                assert shared["high_recall"]["breakdown"]==e["locked"]["cal_recall80"]["breakdown"]
                assert shared["strict"]["breakdown"]==e["locked"]["cal_strict"]["breakdown"]
                assert historical["cal_recall80"]["fp"]==e["ranking"]["first_group_at_recall80"]["fp"]
                assert historical["area"]["tp"]==e["ranking"]["max_tp_at_area_budget"]
            change = None
            if locks.get("cal_recall80") is not None:
                _, found = track_alerts(tagged[key],scenes,locks["cal_recall80"]["threshold"])
                change = turnover(raw_hits,found,scenes)
            checks[key] = dict(width=plan[key][1], shared_baseline_thresholds=shared,
                               own_early_working_points=locks, retrospective=historical,
                               turnover_at_own_high_recall_against_original=change)
        output_scopes[scope] = dict(ships=ships,area_km2=area,extra_budget=int(area//1000),
                                    support=observations, high_original_known_objects=identity, methods=checks)
    save(output,dict(lock_sha256=sha256(fixed).hexdigest(),
                     common_lock_sha256=sha256(audit.ordinary(common_lock).read_bytes()).hexdigest() if common_lock else None,
                     fixed_original_candidates=True,
                     original_metrics_reproduced=True, formal_confirmation_scored=False, scopes=output_scopes))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=("calibrate","calibrate-common","replay"))
    p.add_argument("data",type=Path)
    p.add_argument("project",type=Path)
    p.add_argument("lock_path",type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--common-lock",type=Path)
    a=p.parse_args()
    if a.step in ("calibrate","calibrate-common"):
        calibrate(a.data,a.project,a.lock_path,common_only=a.step=="calibrate-common")
    else:
        replay(a.data,a.project,a.lock_path,a.output or HERE/"results.json",a.common_lock)

