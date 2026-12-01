"""Calibrate all polarimetric models on held-out July sea and replay complete August/September seas."""
import argparse
from collections import Counter,defaultdict
import hashlib
from pathlib import Path
import sys

import numpy as np
from train_scan import HERE,ROOT,EARLY,LATER,adapt,split,retained,ARMS,get,put,scan
sys.path.insert(0,str(ROOT/"multidate_dense_control"))
from assess import later_score,mark,summaries,perf


def calibrate(data):
    scan.geolibs()
    cache=data/HERE.name
    by_day={}
    marks=defaultdict(list)
    total_n=0
    total_area=0.
    for day in EARLY:
        _,entries,aff,inv=adapt.read_truth(day,data)
        subset=retained(entries,cache/day)
        refs=[(k,p) for k,p,r,c in subset if split(day,r,c)=="cal" and adapt.inside(r,c)]
        roles=Counter(k for k,_ in refs)
        area=get(HERE/f"scan_{day}.json")["area_km2"]
        total_n+=roles["ship"];total_area+=area
        by_day[day]=dict(area_km2=area,roles=roles)
        with np.load(cache/(day+"_calls.npz")) as z:
            assert set(z.files)==set(ARMS)
            for arm in z.files:marks[arm].extend(mark(z[arm],refs,aff,inv))
    locks={}
    early={}
    for arm,rows in marks.items():
        rows.sort(key=lambda r:-r[0])
        t,at,diag=perf(rows,total_n,total_area)
        locks[arm]=t
        early[arm]=dict(locked={k:at(v) for k,v in t.items()},ranking=diag)
    put(HERE/"thresholds.json",dict(locks=locks,calibration_dates=by_day,combined_ships=total_n,combined_area_km2=total_area))
    put(HERE/"calibration.json",early)
    print(locks,flush=True)


def evaluate(data):
    scan.geolibs()
    cache=data/HERE.name
    lock_file=HERE/"thresholds.json"
    locks=get(lock_file)["locks"]
    pooled=defaultdict(lambda:defaultdict(list))
    totals=defaultdict(lambda:[0,0.])
    for day in LATER:
        old= data/"dense_later_replay"/day
        original,previous,aff,inv,manifest=later_score.get_refs(day,old)
        from grid import common
        forward=common(day)[-2]
        pos=[]
        for role,p in previous:
            a,b,c=p;lon,lat=np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
            c,r=np.floor((~aff)*forward.transform(lon,lat)).astype(int)
            pos.append((role,p,r,c))
        joint=[(k,p) for k,p,_,_ in retained(pos,cache/day)]
        report={}
        scopes={"searchable":(joint,get(HERE/f"grid_{day}.json")["area_km2"]),
                "original":(original,manifest["original_area_km2"])}
        meta={}
        with np.load(cache/(day+"_calls.npz")) as z:
            for name,(refs,area) in scopes.items():
                roles=Counter(k for k,_ in refs)
                n=roles["ship"];totals[name][0]+=n;totals[name][1]+=area
                meta[name]=dict(roles=roles,area_km2=area,integer_extra_budget=int(area//1000))
                for arm in z.files:
                    m=mark(z[arm],refs,aff,inv)
                    pooled[name][arm].extend(m)
                    report.setdefault(arm,{})[name]=summaries(m,n,area,locks[arm])
        put(HERE/f"scores_{day}.json",dict(models=report,scopes=meta,baseline_vh_admitted_reference_rows=len(previous),
               thresholds_sha256=hashlib.sha256(lock_file.read_bytes()).hexdigest(),reference_labels_independently_replayed=True))
        print(day,meta,flush=True)
    result={}
    for scope,arms in pooled.items():
        n,area=totals[scope]
        result[scope]=dict(ships=n,area_km2=area,models={k:summaries(sorted(m,key=lambda r:-r[0]),n,area,locks[k]) for k,m in arms.items()})
    put(HERE/"pooled.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("calibrate","evaluate"));p.add_argument("data",type=Path)
    a=p.parse_args()
    calibrate(a.data) if a.stage=="calibrate" else evaluate(a.data)

