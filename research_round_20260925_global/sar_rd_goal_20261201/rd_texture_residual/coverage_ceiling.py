"""Test geometric room for any score correction restricted to physically supported windows."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"rd_envelope_ceiling"))
from audit_ceiling import associations, evaluator, max_assign

LATER=("20200824","20200910")
SCOPES={"full_supported":"full","external_supported":"sub"}
SUPPORTS=("complete_100m","masked_100m","complete_60m","center_only")


def support_grid(data,day,calls):
    offsets=np.arange(-2,3)
    tiles=defaultdict(list)
    for i,(r,c) in enumerate(calls[:,1:].astype(int)):
        tiles[(r//512)*512,(c//512)*512].append(i)
    result=np.empty((len(calls),len(SUPPORTS)),bool)
    for (r,c),part in tiles.items():
        with np.load(data/"dense_polar_channels"/day/f"{r}_{c}.npz",allow_pickle=False) as f:
            domain=f["domain"]
            row,col=(calls[part,1:].astype(int)-f["offset"]).T
        rr=row[:,None,None]+offsets[None,:,None]
        cc=col[:,None,None]+offsets[None,None,:]
        h,w=domain.shape
        within=(rr>=0)&(rr<h)&(cc>=0)&(cc<w)
        sensed=within&domain[rr.clip(0,h-1),cc.clip(0,w-1)]
        inner=sensed[:,1:4,1:4].all((1,2))
        result[part]=np.column_stack((sensed.all((1,2)),inner&(sensed.sum((1,2))>=20),
                                     inner,sensed[:,2,2]))
    assert np.all(result[:,1:]>=result[:,:-1]) and result[:,-1].all()
    return dict(zip(SUPPORTS,result.T))


def necessary(all_days,mode,labels,budget):
    hard=np.concatenate([x["calls"][(~x["support"][mode])&x[labels],0] for x in all_days.values()])
    floor=float(np.sort(hard)[::-1][budget]) if len(hard)>budget else None
    output={}
    for day,x in all_days.items():
        valid=x["support"][mode]
        hits=x["calls"][:,0]
        possible=valid if floor is None else valid|(hits>floor)
        if floor is None:
            possible=np.ones(len(valid),bool)
        ka,cu,ed=max_assign(np.flatnonzero(possible),x["adjacent"],x["events"])
        covered,_,_=max_assign(np.flatnonzero(valid),x["adjacent"],x["events"])
        forced=0 if floor is None else int((~valid&x[labels]&(hits>=floor)).sum())
        output[day]=dict(valid_candidates=int(valid.sum()),potential_retained_candidates=int(possible.sum()),
            known_ships_reachable_by_adjustable_candidates=covered,
            maximum_one_to_one_known_ship_matches=ka,possible_candidate_links_to_ships=ed,
            distinct_reachable_known_ships=cu,required_false_if_threshold_is_at_boundary=forced)
    if floor is not None:
        assert sum(x["required_false_if_threshold_is_at_boundary"] for x in output.values())>budget
    return dict(number_of_definite_extra_in_fallback=len(hard),threshold_strictly_above=floor,
                by_day=output,max_match_cap=sum(v["maximum_one_to_one_known_ship_matches"] for v in output.values()))


def run(data):
    evaluator.scan.geolibs()
    by_scope=defaultdict(dict)
    for day in LATER:
        refs,aff,inv=evaluator.reference_sets(day,data)
        with np.load(data/HERE.name/f"{day}_patches.npz",allow_pickle=False) as f:
            for scope,short in SCOPES.items():
                events,area=refs[scope]
                calls=f[short+"_calls"]
                valid=support_grid(data,day,calls)
                np.testing.assert_array_equal(valid["complete_100m"],f[short+"_valid"])
                eq,explicit,extra=associations(calls,events,aff,inv)
                by_scope[scope][day]=dict(roles=Counter(k for k,_ in events),area=area,events=len(events),
                    calls=calls,support=valid,adjacent=eq,explicit=explicit,extra=extra)
    summaries={}
    for scope,days in by_scope.items():
        boats=sum(v["roles"]["ship"] for v in days.values())
        area=sum(v["area"] for v in days.values())
        max_extra=int(area//1000)
        summaries[scope]=dict(ships=boats,measured_area_km2=area,integer_extra_limit=max_extra,
           need_80_percent=(4*boats+4)//5,variants={mode:{k:necessary(days,mode,k,max_extra)
                   for k in ("explicit","extra")} for mode in SUPPORTS})
    (HERE/"coverage_ceiling.json").write_text(json.dumps(summaries,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    run(parser.parse_args().data)
