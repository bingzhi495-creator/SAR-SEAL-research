"""Independent frozen-output replay for known historical civilian tracks and dated fixed facilities."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from shapely import from_wkb
from shapely.geometry import Point,shape

from finland import PRODUCT,epoch,load_day
from focused_fixed import eligible_facilities
from screen import HERE,list_raw,masks,read,write


def bracket(series,t,limit):
    result={}
    for key,v in series.items():
        deltas=np.asarray(sorted(v))-t
        left=np.where((deltas>=-limit)&(deltas<=0))[0]
        right=np.where((deltas>=0)&(deltas<=limit))[0]
        if not len(left) or not len(right):continue
        a,b=sorted(v)[left[-1]],sorted(v)[right[0]]
        if len(v[a])!=1 or len(v[b])!=1:continue
        x,y=np.asarray(next(iter(v[a]))),np.asarray(next(iter(v[b])))
        result[key]=x if a==b else x+(t-a)/(b-a)*(y-x)
    return result


def matches(arr,reference,tolerance):
    if len(arr)==0 or len(reference)==0:
        return set(),set()
    ds=np.linalg.norm(reference[:,None,:]-arr[None,:,:],axis=2)
    feasible=ds<=tolerance
    n,m=ds.shape
    missing=(n+1)*tolerance
    cost=np.concatenate([np.where(feasible,ds,missing*2),np.full((n,n),missing)],axis=1)
    rr,cs=linear_sum_assignment(cost)
    chosen={int(c) for r,c in zip(rr,cs) if c<m}
    assert len(chosen)==np.count_nonzero(maximum_bipartite_matching(csr_matrix(feasible),perm_type="column")>=0)
    return chosen,set(np.where(feasible.any(axis=0))[0])


def run(project,data):
    experiment=HERE.parent/"finnish_independent_sea";private=data/"finnish_independent_sea/private"
    sealed=read(experiment/"blind.json")
    assert sealed["searched_without_ship_reference"] and sealed["group"]==3
    domain_bytes=(private/"domain_3.wkb").read_bytes()
    assert hashlib.sha256(domain_bytes).hexdigest()==sealed["domain_sha256"]
    blind=private/"blind.npz"
    assert hashlib.sha256(blind.read_bytes()).hexdigest()==sealed["blind_sha256"]
    domain=from_wkb(domain_bytes)
    assert abs(domain.area/1e6-sealed["area_km2"])<1e-8
    archive=data/HERE.name
    t=read(experiment/"signal.json")
    target=(epoch(t["first_utc"])+epoch(t["last_utc"]))/2
    clocks,civil,_=load_day(archive)
    water=masks(archive,data)["FIN"]
    parent=list_raw(project,data)[PRODUCT].intersection(water)
    burst=shape(read(data/"finnish_independent_sea/selected_geometry.json")).intersection(water)
    conv=Transformer.from_crs(4326,3035,always_xy=True)
    def projected(ll):
        return np.asarray(conv.transform(*ll))
    fixed=[p for r,p in eligible_facilities(archive)]
    fixed_count=dict(mother_water=sum(parent.covers(p) for p in fixed),nominal_burst_water=sum(burst.covers(p) for p in fixed))
    fx=np.asarray([projected([p.x,p.y]) for p in fixed])
    inside=np.asarray([point for point in fx if domain.covers(Point(point))]).reshape(-1,2)
    fixed_count["searched_core"]=len(inside)
    reference={}
    report={}
    secondary={}
    for k,series in clocks.items():
        for lim in (15,30):
            pts=bracket(series,target,lim)
            ids={i for i,ll in pts.items() if domain.covers(Point(projected(ll)))}
            types=Counter(civil[i] for i in ids if i in civil)
            label=k+"_"+str(lim)
            reference[label]=dict(core_all_keys=len(ids),core_civilian_keys=sum(types.values()),core_civilian_classes=dict(types),
                nominal_burst_all_keys=sum(burst.covers(Point(ll)) for ll in pts.values()),
                nominal_burst_civilian_keys=sum(burst.covers(Point(ll)) for i,ll in pts.items() if i in civil))
            secondary[label]=(np.array([projected(pts[i]) for i in sorted(ids)]).reshape(-1,2),
                              np.array([projected(pts[i]) for i in sorted(ids) if i in civil]).reshape(-1,2))
    published=read(experiment/"results.json") if (experiment/"results.json").exists() else None
    equal=0
    with np.load(blind) as f:
        for tag in f.files:
            a=f[tag]
            assert a.shape[1]==4 and np.all(a[:,0]==3) and np.isfinite(a).all()
            arm,setting=tag.split("__")
            assert len(a)==sealed["reports"][arm]["detected"][setting]
            arr=a[:,-2:]
            fixed_assigned,fixed_candidate=matches(arr,inside,240)
            entry={}
            for label,(all_ship,confirmed) in secondary.items():
                measures={}
                for name,positions in (("all_broadcasts",all_ship),("five_civilian_categories",confirmed)):
                    for r in (120,200,240):
                        assigned,candidates=matches(arr,positions,r)
                        if published:
                            scored=published["tables"][label][name]["metrics"][tag][str(r)]
                            assert [scored["hits"],scored["reference_without_match"],scored["alarms_without_matched_reference"]]==[
                                len(assigned),len(positions)-len(assigned),len(arr)-len(assigned)]
                            assert published["tables"][label][name]["distinct_records"]==len(positions)
                            equal+=1
                        if label=="receiver_30" and r==240:
                            measures[name]=len(assigned)
                            if name=="five_civilian_categories":
                                measures["assigned_both_independent_matchings"]=len(assigned&fixed_assigned)
                                measures["candidate_alarm_within_240m_of_both"]=len(candidates&fixed_candidate)
                if label=="receiver_30":
                    entry=measures
            report[tag]=dict(emitted=len(arr),paired_facilities=len(fixed_assigned),
                alarms_near_any_facility=len(fixed_candidate),**entry)
    return dict(source_blind_sha256=sealed["blind_sha256"],source_domain_sha256=sealed["domain_sha256"],
                reference_timestamp="midpoint of first and last measured pulses",
                unique_effective_area_km2=domain.area/1e6,
                fixed_2017_facilities=fixed_count,track_admission=reference,one_to_one_radius_m=240,
                independent_ais_checks_equal_to_original=equal,
                compared_original_results=published is not None,reported_settings=len(report),all_settings=report,
                true_precision=None,whole_sea_false_alarm_rate=None)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("project",type=Path);a.add_argument("data",type=Path)
    args=a.parse_args();write(HERE/"locked_association.json",run(args.project,args.data))

