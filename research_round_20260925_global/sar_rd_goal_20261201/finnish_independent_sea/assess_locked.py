"""Offline one-to-one matching of previously locked Finnish search outputs against anonymous historical broadcasts."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from shapely import from_wkb
from shapely.geometry import Point

from select_area import HERE,read,write
sys.path.insert(0,str(HERE.parent/"independent_public_coastal_pairs"))
from finland import at,load_day


def score(detected,all_ref,radius,reference_function):
    xy=np.array([v[0] for v in all_ref.values()],dtype=float).reshape(-1,2)
    labels=np.array([v[1] for v in all_ref.values()],dtype=str)
    n,m=len(xy),len(detected)
    distance=cdist(xy,detected[:,2:])
    cost=np.full((n,m+n),float(n+1))
    cost[:,:m]=np.where(distance<=radius,distance/radius,2.*(n+1))
    row,col=linear_sum_assignment(cost)
    selected=col<m
    hits=int(selected.sum())
    groups=dict(Counter(labels[row[selected]].tolist()))
    points=detected[:,[0,2,3]]
    check={k:{3:v[0]} for k,v in all_ref.items()}
    ids,d=reference_function(points,check,radius)
    assert len(ids)==hits and abs(sum(d)-distance[row[selected],col[selected]].sum())<1e-6
    return dict(reference_count=n,alarms=m,hits=hits,reference_without_match=n-hits,
                alarms_without_matched_reference=m-hits,matched_by_category=groups,
                hits_over_known=n and hits/n if n else None)


def run(project,data):
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from associate import associate
    local=data/HERE.name/"private"
    meta=read(HERE/"blind.json")
    locked=local/"blind.npz";boundary=local/"domain_3.wkb"
    assert meta["searched_without_ship_reference"] and meta["group"]==3
    assert sha256(locked.read_bytes()).hexdigest()==meta["blind_sha256"]
    assert sha256(boundary.read_bytes()).hexdigest()==meta["domain_sha256"]
    zone=from_wkb(boundary.read_bytes());assert zone.is_valid
    conv=Transformer.from_crs(4326,3035,always_xy=True).transform
    packet=read(HERE/"signal.json")
    t=(datetime.fromisoformat(packet["first_utc"]).timestamp()+datetime.fromisoformat(packet["last_utc"]).timestamp())/2
    clocks,types,_=load_day(data/"independent_public_coastal_pairs")
    outcomes={};sets={}
    with np.load(locked,allow_pickle=False) as records:
        for clock,series in clocks.items():
            for sec in (15,30):
                candidates=at(series,t,sec)
                kept={}
                for key,p in candidates.items():
                    xy=np.array(conv(*p))
                    if zone.covers(Point(*xy)):
                        kept[key]=(xy,types.get(key,"unconfirmed"))
                typed={k:v for k,v in kept.items() if v[1]!="unconfirmed"}
                output={}
                for name,refs in (("all_broadcasts",kept),("five_civilian_categories",typed)):
                    table={}
                    for k in records.files:
                        a=records[k]
                        arm,setting=k.split("__")
                        assert meta["reports"][arm]["detected"][setting]==len(a)
                        table[k]={str(r):score(a,refs,r,associate) for r in (120,200,240)}
                    output[name]=dict(distinct_records=len(refs),category_counts=dict(Counter(v[1] for v in refs.values())),metrics=table)
                outcomes[clock+"_"+str(sec)]=output
                sets[clock,sec]=set(kept)
    write(HERE/"results.json",dict(group=3,area_km2=meta["area_km2"],primary="receiver_30/five_civilian_categories/sea_background_rd__source/240",
         blind_sha256=meta["blind_sha256"],focal_time="midpoint of first/last measured pulse",
         receiver_vs_reported_second_shared_at_30s=len(sets["receiver",30]&sets["reported_second",30]),
         known_broadcast_only=True,whole_sea_precision=None,whole_sea_false_alarm_density=None,
         development_confirmations_opened=0,tables=outcomes))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();run(a.project,a.data)
