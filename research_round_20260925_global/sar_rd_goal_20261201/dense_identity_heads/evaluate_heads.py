"""Lock all policies on July only, then evaluate complete and geographically separated development seas."""
import argparse
from pathlib import Path
from collections import Counter,defaultdict
import hashlib
import sys
import numpy as np
from identity_data import HERE,ROOT,POLAR,EARLY,LATER,adapt,get,put,retained,scan,split
sys.path.insert(0,str(ROOT/"multidate_dense_control"))
from assess import mark,perf,summaries,reference_sets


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
        n+=roles["ship"];area+=extent
        with np.load(cache/f"{day}_calls.npz") as calls:
            for method in calls:
                rows[method].extend(mark(calls[method],events,aff,inv))
    cuts={}
    scores={}
    for method,values in rows.items():
        values.sort(key=lambda pair:-pair[0])
        thresholds,at,diag=perf(values,n,area)
        cuts[method]=thresholds
        scores[method]=dict(locked={k:at(v) for k,v in thresholds.items()},ranking=diag)
    assert cuts["ordinary"]==get(POLAR/"thresholds.json")["locks"]["aligned"]
    put(HERE/"thresholds.json",dict(locks=cuts,by_day=days,ships=n,area_km2=area,ordinary_prior_thresholds_exact=True))
    put(HERE/"calibration.json",scores)


def evaluate(data):
    scan.geolibs()
    lockfile=HERE/"thresholds.json"
    locks=get(lockfile)["locks"]
    combined=defaultdict(lambda:defaultdict(list))
    totals=defaultdict(lambda:[0,0.])
    for day in LATER:
        scopes,aff,inv=reference_sets(day,data)
        report=defaultdict(dict)
        meta={}
        old=get(POLAR/f"scores_{day}.json")["models"]["aligned"]
        for scope,(refs,area) in scopes.items():
            n=sum(k=="ship" for k,_ in refs)
            meta[scope]=dict(roles=Counter(k for k,_ in refs),area_km2=area,integer_extra_budget=int(area//1000))
            totals[scope][0]+=n;totals[scope][1]+=area
            suffix="_sub" if scope.startswith("external") else ""
            if scope.endswith("supported"):
                expected=get(HERE/f"scan_{day}.json")["isolated_area_km2" if suffix else "area_km2"]
                assert abs(area-expected)<1e-8
            with np.load(data/HERE.name/f"{day}{suffix}_calls.npz") as calls:
                assert set(calls)==set(locks)
                for method in calls:
                    values=mark(calls[method],refs,aff,inv)
                    combined[scope][method].extend(values)
                    rec=summaries(values,n,area,locks[method])
                    report[method][scope]=rec
                    if method=="ordinary" and not suffix:
                        assert rec==old["searchable" if scope=="full_supported" else "original"]
        put(HERE/f"scores_{day}.json",dict(models=report,scopes=meta,
            all_alarm_roles_reproduced_by_second_matcher=True,ordinary_complete_sea_scores_exact=True,
            july_locks_sha256=hashlib.sha256(lockfile.read_bytes()).hexdigest()))
        print(day,meta,flush=True)
    result={}
    for scope,models in combined.items():
        n,area=totals[scope]
        result[scope]=dict(ships=n,area_km2=area,models={
            k:summaries(sorted(v,key=lambda pair:-pair[0]),n,area,locks[k]) for k,v in models.items()})
    put(HERE/"pooled.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","evaluate"))
    p.add_argument("data",type=Path)
    a=p.parse_args()
    calibrate(a.data) if a.stage=="calibrate" else evaluate(a.data)
