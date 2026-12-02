"""Registered rules before reading site locations: Jan 23 and Jan 28 sealed alarms,
common charted water within the actually searched physical cells. Separate fixed
and moored chart records; report every eligible unshifted reference and also
points retaining coverage after east and west 240 m translations in UTM 18N.
Use original maximum one-to-one matching at 20/50/120 m, all six modalities,
cap5/cap20 and z4, with cap20 at 120 m primary. Translated positions are paired
negative controls, not known empty locations. Independent verification uses
direct membership in original grid-cell polygons and a second assignment
algorithm. Same-alert possible overlap with a known broadcast is conditional,
not proof of its identity. No individual coordinates or identifiers exported."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Point

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"newark_axis_tolerance"))
from eval_sources import BASE, PUB, DAYS, day_info, source_refs, GEOD, TO, FROM, READ

GATES=(20,50,120)
SHIFT={"real":0., "east_240m":240., "west_240m":-240.}

def distance(loc,alarms):
    n,m=len(loc),len(alarms)
    if n*m==0:return np.zeros((n,m))
    ll=np.column_stack(FROM.transform(*alarms.T))
    left=np.repeat(loc,len(ll),axis=0);right=np.tile(ll,(len(loc),1))
    return GEOD.inv(*left.T,*right.T)[2].reshape(n,m)

def maximum(dd,r):
    if not dd.size:return 0
    good=dd<=r
    left,right=linear_sum_assignment(np.where(good,dd,(min(dd.shape)+1)*(r+1)))
    return int(good[left,right].sum())

def reference_pool():
    rows=READ(BASE/HERE.name/"private/sites.json")
    assert isinstance(rows,list)
    assert all(row["type"] in ("fixed","moored") for row in rows)
    kinds=np.array([s["type"] for s in rows])
    ll=np.asarray([[s["lon"],s["lat"]] for s in rows],dtype=float).reshape(-1,2)
    assert np.isfinite(ll).all() and (abs(ll[:,1])<90).all()
    return kinds,ll

def fits(ctx,ll):
    return np.asarray([ctx["common"].covers(Point(p)) and ctx["water"].covers(Point(ctx["project"](*p))) and ctx["domain"].covers(Point(TO.transform(*p))) for p in ll],dtype=bool)

def run_day(day,kinds,ll):
    ctx=day_info(day);refs=source_refs(ctx)
    coords=np.column_stack(TO.transform(*ll.T)) if len(ll) else ll
    shifted={"real":ll}
    for name in ("east_240m","west_240m"):
        shifted[name]=np.column_stack(FROM.transform(coords[:,0]+SHIFT[name],coords[:,1])) if len(ll) else ll
    eligible={branch:fits(ctx,q) for branch,q in shifted.items()}
    both=np.logical_and.reduce(list(eligible.values()))
    cats={"all":np.ones(len(ll),dtype=bool),"fixed":kinds=="fixed","moored":kinds=="moored"}
    variants={"full_real":(eligible["real"],("real",)),"common_three_positions":(both,tuple(SHIFT))}
    out={}
    for pop,(admit,branches) in variants.items():
        content={}
        for kind,ok in cats.items():
            subset=admit&ok; branches_out={}
            for branch in branches:
                anchor=shifted[branch][subset];arms={}
                for arm,alarms in ctx["fields"].items():
                    dist=distance(anchor,alarms)
                    water_ships={k:distance(refs[k],alarms) for k in ("bracket60","bracket120","direct_whole_aperture")}
                    entry={}
                    for r in GATES:
                        covered=(dist<=r).any(axis=0)
                        hits=maximum(dist,r)
                        entry[str(r)]={"matched":hits,"unmatched_alerts":len(alarms)-hits,
                           "alerts_admissible_to_any_reference":int(covered.sum()),
                           "alerts_with_possible_aid_and_ship":{k:int(np.count_nonzero(covered&(d<=r).any(axis=0))) for k,d in water_ships.items()} if branch=="real" else None}
                    arms[arm]=entry
                branches_out[branch]=arms
            content[kind]=dict(supported_records=int(subset.sum()),positions=branches_out)
        out[pop]=content
    return dict(original_blind_sha256=DAYS[day][-1],eligible_broadcast_counts={k:len(v) for k,v in refs.items()},
               eligible_after_individual_shift={i:int(j.sum()) for i,j in eligible.items()},alarm_counts={m:len(v) for m,v in ctx["fields"].items()},scopes=out)

def main():
    kinds,ll=reference_pool()
    count=len(ll)
    unique=len({tuple(r) for r in ll})
    by_kind={str(k):int(v) for k,v in zip(*np.unique(kinds,return_counts=True))}
    result={"chart_records":count,"unique_positions":unique,"class_records":by_kind,"distinct_position_class_pairs":len({(tuple(r),k) for r,k in zip(ll,kinds)}),
            "input_unit":"One admitted chart record after upstream historical edition checks, treated as a reference location. Labels on alarms remain unknown.",
            "time_qualification":"Documented chart record near sensor date; visibility and actual identity of an individual radar peak are unconfirmed.",
            "complete_nonship_population":None,"precision":None,
            "days":{day:run_day(day,kinds,ll) for day in ("23","28")}}
    (HERE/"matching.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":main()
