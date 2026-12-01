"""Freeze July 19 spatial calibration and independently check role counts on July 24."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

from hard import DAY,LATE,HERE,PRIOR,START,METHODS,adapt,get,put,scan
sys.path.insert(0,str(PRIOR))
from evaluate import perf,xyz
from verify import reference_counts


def diagnostic(scores,labels,n,area,at):
    end=np.flatnonzero(np.r_[scores[:-1]!=scores[1:],True])
    tp=np.cumsum(labels=="tp")[end]
    fp=np.cumsum((labels!="tp")&(labels!="ignored"))[end]
    assert np.all(np.diff(fp)>=0)
    minimum_at={}
    for target in sorted({65,98,123,math.ceil(.8*n)}):
        ix=np.flatnonzero(tp>=target)
        if len(ix):
            j=ix[0]
            m=at(float(scores[end[j]]))
            assert m["fp"]==fp[ix].min()
            minimum_at[str(target)]=m
        else:
            minimum_at[str(target)]=None
    budget=math.floor(area/1000)
    accepted=fp<=budget
    return dict(at_least_requested_ship_hits=minimum_at,maximum_tp_with_area_budget=int(tp[accepted].max(initial=0)),
                integer_fp_allowed=budget,recall80_hits_required=math.ceil(.8*n))


def score(day,data):
    scan.geolibs()
    from score_ground import mark_scene
    late=day==LATE
    lock_file=HERE/"thresholds.json"
    locks=get(lock_file) if late else {}
    full,entries,aff,inverse=adapt.read_truth(day,data)
    early_held=[(role,p) for role,p,r,c in entries if adapt.inside(r,c) and adapt.split(r,c)=="cal"]
    areas=get(HERE/f"scan_{day}.json")["area_km2"]
    grid=get(data/adapt.SOURCE.name/day/"grid.json")
    scopes=({"searchable":([(k,p) for k,p,_,_ in entries],areas),"original":(full,grid["original_km2"])}
            if late else {"spatial_calibration":(early_held,areas)})
    original=get(PRIOR/f"{day}_scores.json")
    source=get(adapt.SOURCE/"source.json")["source_held"]["position"]["threshold"]
    historic=get(adapt.SOURCE/"thresholds.json")["rd_position"]["strict"]
    results={}
    independent_points=0
    with np.load(data/HERE.name/(day+".npz")) as file:
        assert set(file.files)=={f"{s}_{m}" for s in START for m in METHODS}
        for name in file.files:
            raw=file[name]
            assert np.all(raw[:-1,0]>=raw[1:,0])
            calls=xyz(raw,inverse,aff)
            result={}
            for scope,(events,area) in scopes.items():
                n=sum(k=="ship" for k,_ in events)
                marks,removed=mark_scene(events,calls)
                assert not removed and np.array_equal([v for v,_ in marks],raw[:,0])
                labels=reference_counts(calls,events)
                assert np.array_equal(labels,[k for _,k in marks])
                suggested,at,summary=perf(marks,n,area)
                if not late:
                    locks[name]=dict(source_f1_logit=source,existing_early_strict_logit=historic,**suggested)
                outcomes={k:at(v) for k,v in locks[name].items()}
                for point in outcomes.values():
                    if point is not None:
                        subset=Counter(labels[raw[:,0]>=point["threshold"]])
                        assert subset==point["breakdown"] and point["fn"]+point["tp"]==n
                        independent_points+=1
                result[scope]=outcomes
                result[scope+"_diagnostic"]=summary
                if late:
                    result[scope+"_posthoc"]=diagnostic(raw[:,0],labels,n,area,at)
                if name.endswith("_plain"):
                    prior=original["results"][name.split("_")[0]+"_rd__rd"]
                    assert outcomes==prior[scope] and summary==prior[scope+"_diagnostic"]
            results[name]=result
    if not late:
        put(lock_file,locks)
    scopes_meta={k:dict(area_km2=area,roles=dict(Counter(t for t,_ in events))) for k,(events,area) in scopes.items()}
    record=dict(date=day,models=results,reference_domains=scopes_meta,thresholds_sha256=hashlib.sha256(lock_file.read_bytes()).hexdigest(),
                independently_verified_nonempty_locked_points=independent_points,independent_all_call_role_vectors_match=True,
                baseline_scores_exactly_reproduced=True,operational_precision=None,formal_confirmation="unscored")
    put(HERE/f"scores_{day}.json",record)
    print(day,independent_points,{k:v[next(iter(scopes))+"_diagnostic"]["ap_step_noninterpolated"] for k,v in results.items()},flush=True)


def seed_sensitivity(data):
    scan.geolibs()
    from score_ground import mark_scene
    _,entries,aff,inverse=adapt.read_truth(LATE,data)
    events=[(k,p) for k,p,_,_ in entries]
    n=sum(k=="ship" for k,_ in events)
    area=get(HERE/f"scan_{LATE}.json")["area_km2"]
    rows={}
    with np.load(data/HERE.name/(LATE+"_seeds.npz")) as f:
        for key in f.files:
            raw=f[key]
            calls=xyz(raw,inverse,aff)
            marks,_=mark_scene(events,calls)
            _,at,diag=perf(marks,n,area)
            labels=reference_counts(calls,events)
            assert np.array_equal(labels,[k for _,k in marks])
            cost=diagnostic(raw[:,0],labels,n,area,at)
            rows[key]=dict(ap=diag["ap_step_noninterpolated"],at_80pct=cost["at_least_requested_ship_hits"][str(math.ceil(.8*n))],
                           max_within_area_budget=cost["maximum_tp_with_area_budget"])
    put(HERE/"seed_sensitivity.json",dict(date=LATE,models=rows,thresholds_used_for_deployment=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day",choices=(DAY,LATE));parser.add_argument("data",type=Path)
    parser.add_argument("--per-seed",action="store_true")
    args=parser.parse_args()
    if args.per_seed:
        assert args.day==LATE
        seed_sensitivity(args.data)
    else:
        score(args.day,args.data)
