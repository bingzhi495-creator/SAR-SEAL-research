"""Lock working points on early held-out sea blocks, then evaluate full historical sea."""
import argparse
from collections import Counter
import math
from pathlib import Path
import numpy as np
from adapt import DAY, LATE, HERE, SOURCE, MODE, get, put, read_truth, split, inside, scan


def perf(marked, n, area):
    from score_ground import metrics
    scores=np.array([s for s,_ in marked],dtype=np.float64)
    assert np.all(scores[:-1]>=scores[1:])
    names=("tp","explicit_nonship","unmatched","duplicate","ignored")
    role=np.asarray([names.index(k) for _,k in marked],dtype=np.uint8)
    prefix=np.cumsum(role[:,None]==np.arange(len(names))[None,:],axis=0)
    ends=np.flatnonzero(np.r_[scores[:-1]!=scores[1:],True])
    tp=prefix[ends,0]
    fp=prefix[ends,1:4].sum(axis=1)
    pr=tp/np.maximum(tp+fp,1)
    rec=tp/n
    density=1000*fp/area
    f1=2*tp/(n+tp+fp)
    strict=np.flatnonzero((pr>=.9)&(density<=1)&(tp>0))
    recall80=np.flatnonzero(rec>=.8)
    def first_max(indices, values):
        return int(indices[np.argmax(values[indices])]) if len(indices) else None
    strict_id=first_max(strict,tp)
    f1_id=first_max(np.arange(len(ends)),f1)
    rid=int(recall80[0]) if len(recall80) else None
    def threshold(index):
        return float(scores[ends[index]]) if index is not None else None
    def at(t):
        if t is None:
            return None
        count=int(np.searchsorted(-scores,-t,side="right"))
        acc=Counter({k:int(v) for k,v in zip(names,prefix[count-1]) if v}) if count else Counter()
        m=metrics(acc,n,area,t)
        m["p90_r80_d1"]=bool(m["precision"] is not None and m["precision"]>=.9 and
                             m["recall"]>=.8 and m["fp_per_1000_km2"]<=1)
        return m
    locks={"cal_best_f1":threshold(f1_id),"cal_strict":threshold(strict_id),"cal_recall80":threshold(rid)}
    diag=dict(candidates=len(marked),maximum_possible_hits_at_all_emitted_calls=int(tp[-1]),
        ap_step_noninterpolated=float(np.sum(np.diff(np.r_[0,rec])*pr)),
        largest_recall_at_precision90_density1=(float(rec[strict_id]) if strict_id is not None else 0.),
        any_joint_p90_r80_d1=bool(np.any((pr>=.9)&(density<=1)&(rec>=.8))))
    return locks,at,diag


def xyz(calls, inverse, aff):
    score,row,col=calls.T
    lon,lat=np.deg2rad(inverse.transform(*(aff*(col+.5,row+.5))))
    p=6371008.8*np.column_stack([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    return [(s,point,"mosaic") for s,point in zip(score,p)]


def run(day,data):
    scan.geolibs()
    from score_ground import mark_scene,metrics
    folder=data/SOURCE.name/day
    late=day==LATE
    if late:
        locked=get(HERE/"thresholds.json")
    else:
        locked={}
    source=get(SOURCE/"source.json")["source_held"]["position"]["threshold"]
    prior=get(SOURCE/"thresholds.json")
    all_ref,entries,aff,inverse=read_truth(day,data)
    kept=[(role,p) for role,p,r,c in entries if late or (inside(r,c) and split(r,c)=="cal")]
    counts=Counter(k for k,_ in kept)
    grid=get(folder/"grid.json")
    area=get(HERE/("scan_"+day+".json"))["area_km2"]
    old=get(SOURCE/(day+".json"))
    full_counts=Counter(k for k,_ in all_ref)
    if late:
        assert dict(counts)==old["inside_references"] and full_counts==old["all_references"]
    else:
        assert dict(counts)==get(HERE/"split.json")["roles"]["cal"]
    result={}
    with np.load(data/HERE.name/(day+".npz")) as maps:
        for key in maps:
            calls=xyz(maps[key],inverse,aff)
            marked,merged=mark_scene(kept,calls)
            assert not merged and len(marked)==len(calls)
            candidates,summary,diag=perf(marked,counts["ship"],area)
            signal=key.split("__")[1]
            if not late:
                locked[key]={"source_f1_logit":source,"existing_early_strict_logit":prior[signal+"_position"]["strict"],
                             **candidates}
            outcomes={k:summary(t) for k,t in locked[key].items()}
            if late:
                all_marks,merged=mark_scene(all_ref,calls)
                assert not merged
                _,all_summary,full_diag=perf(all_marks,full_counts["ship"],grid["original_km2"])
                entire={k:all_summary(t) for k,t in locked[key].items()}
                if key.startswith("source__"):
                    for op,orig in (("source_f1_logit","source_f1"),("existing_early_strict_logit","strict")):
                        reference=old["results"][signal+"_position"]["outcomes"][orig]
                        for column in ("tp","fn","fp","precision","recall","fp_per_1000_km2","breakdown"):
                            assert outcomes[op][column]==reference[column]
                            assert entire[op][column]==reference["all_reference_area"][column]
                result[key]=dict(searchable=outcomes,original=entire,searchable_diagnostic=diag,original_diagnostic=full_diag)
            else:
                result[key]=dict(spatial_calibration=outcomes,spatial_calibration_diagnostic=diag)
    if not late:
        put(HERE/"thresholds.json",locked)
    out=dict(date=day,searchable_area_km2=area,references=counts,joint_target=dict(precision=.9,
        recall=.8,benchmark_fp_per_1000_km2=1),largest_integer_fp_allowed=math.floor(area/1000),
        results=result,operational_false_alert_density=None,formal_confirmation="unscored")
    if late:
        out.update(original_area_km2=grid["original_km2"],original_references=full_counts,
                   source_original_operating_point_counts_reproduced=True)
    put(HERE/(day+"_scores.json"),out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("day",choices=[DAY,LATE])
    p.add_argument("data",type=Path)
    a=p.parse_args()
    run(a.day,a.data)
