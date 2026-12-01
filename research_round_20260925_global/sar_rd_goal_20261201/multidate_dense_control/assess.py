"""Lock pooled July calibration and score each full or spatially independent later domain."""
import argparse
from collections import Counter,defaultdict
import hashlib
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import shapely
from shapely.geometry import Point

from experiment import HERE,ROOT,EARLY,FIRST,SECOND,LATER,START,ARMS,get,put,folder,scan,adapt,split

sys.path.insert(0,str(ROOT/"ossdd_dense_adaptation"))
from evaluate import perf,xyz
from verify import reference_counts
sys.path.insert(0,str(ROOT/"dense_later_replay"))
from grid import common
spec=importlib.util.spec_from_file_location("later_score",ROOT/"dense_later_replay/score.py")
later_score=importlib.util.module_from_spec(spec)
spec.loader.exec_module(later_score)


def mark(raw,events,aff,inverse):
    from score_ground import mark_scene
    calls=xyz(raw,inverse,aff)
    rows,n=mark_scene(events,calls)
    assert n==0 and np.array_equal([k for _,k in rows],reference_counts(calls,events))
    return rows


def calibrate(data,equal_only=False):
    scan.geolibs()
    stacked=defaultdict(list)
    cache=data/HERE.name
    areas=0.
    n=0
    by_day={}
    for day in EARLY:
        _,entries,aff,inv=adapt.read_truth(day,data)
        events=[(k,p) for k,p,r,c in entries if split(day,r,c)=="cal" and adapt.inside(r,c)]
        roles=Counter(k for k,_ in events)
        area=get(HERE/f"scan_{day}.json")["area_km2"]
        by_day[day]=dict(roles=roles,area_km2=area)
        n+=roles["ship"];areas+=area
        with np.load(cache/(day+("_equal" if equal_only else "")+".npz")) as ar:
            for k in ar.files:
                stacked[k].extend(mark(ar[k],events,aff,inv))
    locks={}
    for k,m in stacked.items():
        t,_,_=perf(sorted(m,key=lambda v:-v[0]),n,areas)
        locks[k]=t
    put(HERE/("thresholds_equal.json" if equal_only else "thresholds.json"),dict(date_roles=by_day,combined_ships=n,combined_area_km2=areas,locks=locks))
    print(n,areas,locks,flush=True)


def summaries(marks,n,area,locks):
    from score_ground import metrics
    if marks and n:
        result=later_score.summarize(marks,n,area,locks)
        return result
    rows={}
    for key,cut in locks.items():
        if cut is None:
            rows[key]=None
        else:
            m=metrics(Counter(k for s,k in marks if s>=cut),n,area,cut)
            m["p90_r80_d1"]=False
            rows[key]=m
    return dict(locked=rows,ranking=dict(candidates=len(marks),ap_step_noninterpolated=None if n==0 else 0.,
                maximum_possible_hits_at_all_emitted_calls=0,first_group_at_recall80=None,max_tp_at_area_budget=0,
                any_joint_p90_r80_d1=False))


def reference_sets(day,data):
    cache=data/HERE.name
    src=folder(data,day)
    all_refs,admitted,aff,inv,manifest=later_score.get_refs(day,src)
    sea=shapely.from_wkb((cache/(day+"_subdomain.wkb")).read_bytes())
    forward=common(day)[-2]
    g=get(HERE/"geography.json")["later_subdomains"][day]
    nominal=[]
    subset=[]
    with np.load(cache/(day+"_domain.npz")) as mask:
        for k,p in all_refs:
            a,b,c=p
            lo,la=np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
            xy=forward.transform(lo,la)
            if sea.covers(Point(*xy)):
                nominal.append((k,p))
            c,r=np.floor((~aff)*xy).astype(int)
            row,col=r//512*512,c//512*512
            name=f"{row}_{col}"
            if name in mask and mask[name][r-row,c-col]:
                subset.append((k,p))
    return dict(full_supported=(admitted,manifest["area_km2"]),full_nominal=(all_refs,manifest["original_area_km2"]),
                external_supported=(subset,g["area_km2"]),external_nominal=(nominal,g["subdomain_projected_nominal_area_km2"])),aff,inv


def evaluate(data,equal_only=False):
    scan.geolibs()
    suffix="_equal" if equal_only else ""
    lock_file=HERE/f"thresholds{suffix}.json"
    locks=get(lock_file)["locks"]
    cache=data/HERE.name
    pooled=defaultdict(lambda:defaultdict(list))
    totals=defaultdict(lambda:[0,0.])
    for day in LATER:
        scopes,aff,inv=reference_sets(day,data)
        result={}
        meta={}
        for scope,(refs,area) in scopes.items():
            roles=Counter(k for k,_ in refs)
            n=roles["ship"]
            totals[scope][0]+=n;totals[scope][1]+=area
            meta[scope]=dict(area_km2=area,roles=roles,allowed_extra=int(area//1000))
            with np.load(cache/(day+suffix+("_sub" if scope.startswith("external") else "")+".npz")) as f:
                for k in f.files:
                    m=mark(f[k],refs,aff,inv)
                    pooled[scope][k].extend(m)
                    rec=summaries(m,n,area,locks[k])
                    if scope=="full_supported" and not equal_only and not k.endswith("_double"):
                        init,tag=k.split("_",1)
                        prior=get(ROOT/"dense_later_replay"/f"{day}_scores_hard.json")["models"][init+("_plain__rd" if tag=="single" else "_hard__rd")]["searchable"]["ranking"]
                        assert rec["ranking"]==prior
                    result.setdefault(k,{})[scope]=rec
        put(HERE/f"scores{suffix}_{day}.json",dict(scopes=meta,models=result,
                  thresholds_sha256=hashlib.sha256(lock_file.read_bytes()).hexdigest(),all_call_roles_independently_reproduced=True))
        print(day,meta,flush=True)
    total={}
    for scope,tables in pooled.items():
        n,area=totals[scope]
        total[scope]=dict(ships=n,area_km2=area,models={
            k:summaries(sorted(m,key=lambda v:-v[0]),n,area,locks[k]) for k,m in tables.items()})
    put(HERE/f"pooled{suffix}.json",total)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("calibrate","evaluate"));p.add_argument("data",type=Path)
    p.add_argument("--equal-only",action="store_true")
    a=p.parse_args()
    calibrate(a.data,a.equal_only) if a.stage=="calibrate" else evaluate(a.data,a.equal_only)
