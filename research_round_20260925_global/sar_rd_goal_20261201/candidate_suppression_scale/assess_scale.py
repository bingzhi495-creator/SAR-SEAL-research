"""Replay historical reference-priority matching and an independent bipartite geometric ceiling."""
from pathlib import Path
from collections import Counter,defaultdict
import os
import json
import sys
from hashlib import sha256

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE=Path(__file__).resolve().parent
DATA=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
sys.path.insert(0,str(HERE.parent/"dense_polar_channels"))
import score_polar as base
from assess import xyz
from grid import common

OUT=DATA/HERE.name/"private"
ORIGIN=HERE.parent/"dense_polar_channels"
ARMS=("hard240","hard120","two_radius","before")
get=base.get


def write(name,obj):
    file=HERE/name
    stage=file.with_suffix(".part")
    stage.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")
    stage.replace(file)


def reference(day):
    grid=DATA/ORIGIN.name/day
    if day in base.EARLY:
        _,entries,aff,inv=base.adapt.read_truth(day,DATA)
        refs=[(k,p) for k,p,r,c in base.retained(entries,grid) if base.split(day,r,c)=="cal" and base.adapt.inside(r,c)]
        return {"searchable":(refs,get(ORIGIN/f"scan_{day}.json")["area_km2"])},aff,inv
    original,prev,aff,inv,manifest=base.later_score.get_refs(day,DATA/"dense_later_replay"/day)
    forward=common(day)[-2]
    candidates=[]
    for k,pt in prev:
        a,b,c=pt
        lon,lat=np.rad2deg([np.arctan2(b,a),np.arctan2(c,np.hypot(a,b))])
        col,row=np.floor((~aff)*forward.transform(lon,lat)).astype(int)
        candidates.append((k,pt,row,col))
    seen=[(k,p) for k,p,_,_ in base.retained(candidates,grid)]
    return {"searchable":(seen,get(ORIGIN/f"grid_{day}.json")["area_km2"]),
            "original":(original,manifest["original_area_km2"])},aff,inv


def ceiling(raw,refs,aff,inv,achieved):
    ship=np.asarray([p for role,p in refs if role=="ship"])
    calls=np.asarray([p for _,p,_ in xyz(raw,inv,aff)])
    tree=cKDTree(calls)
    neighbors=tree.query_ball_point(ship,200.)
    r=[];c=[]
    for k,v in enumerate(neighbors):
        r.extend([k]*len(v));c.extend(v)
    graph=csr_matrix((np.ones(len(c),dtype=np.uint8),(r,c)),shape=(len(ship),len(calls)))
    m=maximum_bipartite_matching(graph,perm_type="column")
    maxima=int((m>=0).sum())
    assert achieved<=maxima<=len(ship)
    return dict(ships_with_at_least_one_peak=sum(bool(q) for q in neighbors),max_one_to_one_ship_hits=maxima,
                original_score_order_hits=achieved,ship_references=len(ship),
                no_peak_within_200m=sum(not q for q in neighbors),geometric_assignment_slack=maxima-achieved)


def early():
    joint=defaultdict(list);domains={};audit={}
    for day in base.EARLY:
        scopes,aff,inv=reference(day);refs,area=scopes["searchable"]
        roles=dict(Counter(k for k,_ in refs));domains[day]=dict(roles=roles,area_km2=area)
        with np.load(OUT/(day+".npz")) as f:
            records={}
            for arm in ARMS:
                raw=f[arm];m=base.mark(raw,refs,aff,inv)
                joint[arm].extend(m)
                records[arm]=ceiling(raw,refs,aff,inv,sum(role=="tp" for _,role in m))
            audit[day]=records
    n=sum(x["roles"]["ship"] for x in domains.values());area=sum(x["area_km2"] for x in domains.values())
    assert n==88
    locks={};cal={}
    for arm,m in joint.items():
        m.sort(key=lambda v:-v[0]);t,_,_=base.perf(m,n,area)
        locks[arm]=t
        cal[arm]=base.summaries(m,n,area,t)
    assert locks["hard240"]==get(ORIGIN/"thresholds.json")["locks"]["aligned"]
    write("thresholds.json",dict(locks=locks,calibration_roles_and_sea=domains,total_ships=n,total_area_km2=area))
    write("calibration.json",dict(models=cal,ceilings_by_day=audit))


def later():
    lock_path=HERE/"thresholds.json";locked=get(lock_path)["locks"]
    pooled=defaultdict(lambda:defaultdict(list));den=defaultdict(lambda:[0,0.])
    all_days={};bounds={};exposures={}
    for day in base.LATER:
        scopes,aff,inv=reference(day);report={};fl={};dom={}
        with np.load(OUT/(day+".npz")) as f:
            for name,(refs,area) in scopes.items():
                roles=dict(Counter(k for k,_ in refs));n=roles["ship"]
                dom[name]=dict(roles=roles,area_km2=area)
                den[name][0]+=n;den[name][1]+=area
                date_results={};bd={}
                for arm in ARMS:
                    raw=f[arm];m=base.mark(raw,refs,aff,inv)
                    pooled[name][arm].extend(m)
                    out=base.summaries(m,n,area,locked[arm])
                    bd[arm]=ceiling(raw,refs,aff,inv,out["ranking"]["maximum_possible_hits_at_all_emitted_calls"])
                    if arm=="hard240":
                        old=get(ORIGIN/f"scores_{day}.json")["models"]["aligned"][name]
                        assert old==out
                    _,at,_=base.perf(m,n,area)
                    out["common_original_thresholds"]={k:at(v) for k,v in locked["hard240"].items()}
                    date_results[arm]=out
                report[name]=date_results;fl[name]=bd
        all_days[day]=report;bounds[day]=fl;exposures[day]=dom
    result={}
    for name,models in pooled.items():
        n,area=den[name];result[name]={}
        for arm,m in models.items():
            m.sort(key=lambda v:-v[0]);out=base.summaries(m,n,area,locked[arm])
            if arm=="hard240":assert out==get(ORIGIN/"pooled.json")[name]["models"]["aligned"]
            _,at,_=base.perf(m,n,area)
            out["common_original_thresholds"]={k:at(v) for k,v in locked["hard240"].items()}
            result[name][arm]=out
    write("west_africa.json",dict(early_lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),later_areas=exposures,
            dates=all_days,geometry_vs_original_score_order_per_date=bounds,pooled=result,
            whole_sea_operational_precision=None,true_false_alarm_density=None,untouched_confirmation="unscored"))


if __name__=="__main__":
    base.scan.geolibs();early();later()

