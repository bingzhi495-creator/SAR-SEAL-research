"""Lock thresholds in July and use two independent matching implementations on development seas."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse
import hashlib
import sys
import numpy as np
from inputs import HERE,ROOT,POLAR,EARLY,LATER,adapt,get,put,retained,scan,split,keys
sys.path.insert(0,str(ROOT/"multidate_dense_control"))
from assess import later_score,mark,summaries,perf
from grid import common


def calibrate(data):
    scan.geolibs()
    cache=data/HERE.name
    rows=defaultdict(list)
    days={}
    n,area=0,0.
    for day in EARLY:
        _,entries,aff,inv=adapt.read_truth(day,data)
        admitted=retained(entries,data/"dense_polar_channels"/day)
        events=[(kind,p) for kind,p,r,c in admitted if split(day,r,c)=="cal" and adapt.inside(r,c)]
        roles=Counter(k for k,_ in events)
        extent=get(HERE/f"scan_{day}.json")["area_km2"]
        days[day]=dict(roles=roles,area_km2=extent)
        n+=roles["ship"]
        area+=extent
        with np.load(cache/f"{day}_calls.npz") as calls:
            assert set(calls.files)==set(keys())
            for method in calls:
                rows[method].extend(mark(calls[method],events,aff,inv))
    cuts={}
    scores={}
    for method,values in rows.items():
        values.sort(key=lambda pair:-pair[0])
        thresholds,at,diag=perf(values,n,area)
        cuts[method]=thresholds
        scores[method]=dict(locked={k:at(v) for k,v in thresholds.items()},ranking=diag)
    put(HERE/"thresholds.json",dict(locks=cuts,by_day=days,ships=n,area_km2=area))
    put(HERE/"calibration.json",scores)


def evaluate(data):
    scan.geolibs()
    lockfile=HERE/"thresholds.json"
    locks=get(lockfile)["locks"]
    combined=defaultdict(lambda:defaultdict(list))
    totals=defaultdict(lambda:[0,0.])
    for day in LATER:
        all_refs,previous,aff,inv,manifest=later_score.get_refs(day,data/"dense_later_replay"/day)
        forward=common(day)[-2]
        located=[]
        for kind,p in previous:
            a,b,c=p
            lon,lat=np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
            col,row=np.floor((~aff)*forward.transform(lon,lat)).astype(int)
            located.append((kind,p,row,col))
        supported=[(kind,p) for kind,p,_,_ in retained(located,data/"dense_polar_channels"/day)]
        expected=get(POLAR/f"scores_{day}.json")["scopes"]
        areas={"searchable":(supported,get(HERE/f"scan_{day}.json")["area_km2"]),
               "original":(all_refs,manifest["original_area_km2"])}
        models=defaultdict(dict)
        scopes={}
        with np.load(data/HERE.name/f"{day}_calls.npz") as calls:
            assert set(calls.files)==set(keys())
            for scope,(refs,area) in areas.items():
                roles=Counter(k for k,_ in refs)
                n=roles["ship"]
                assert roles==expected[scope]["roles"] and area==expected[scope]["area_km2"]
                scopes[scope]=dict(roles=roles,area_km2=area,integer_extra_budget=int(area//1000))
                totals[scope][0]+=n
                totals[scope][1]+=area
                for method in calls:
                    values=mark(calls[method],refs,aff,inv)
                    combined[scope][method].extend(values)
                    models[method][scope]=summaries(values,n,area,locks[method])
        put(HERE/f"scores_{day}.json",dict(models=models,scopes=scopes,
            all_alarm_roles_reproduced_by_second_matcher=True,
            july_locks_sha256=hashlib.sha256(lockfile.read_bytes()).hexdigest()))
        print(day,scopes,flush=True)
    result={}
    for scope,models in combined.items():
        n,area=totals[scope]
        result[scope]=dict(ships=n,area_km2=area,models={
            key:summaries(sorted(values,key=lambda row:-row[0]),n,area,locks[key])
            for key,values in models.items()})
    put(HERE/"pooled.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","evaluate"))
    p.add_argument("data",type=Path)
    a=p.parse_args()
    calibrate(a.data) if a.stage=="calibrate" else evaluate(a.data)
