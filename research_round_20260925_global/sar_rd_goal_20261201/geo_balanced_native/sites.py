"""Define cross-date 200 m nonship proximity groups from confirmed training records."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
import os
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
sys.path[:0]=[str(HERE.parent/"native_rd_bag_expansion"),str(HERE.parent/"native_rd_focus_transfer")]
from fit_bags import DAYS,distances,partitions
from focus_inputs import read,put

RADIUS_M=200.
EARTH_M=6371008.8


def arc(x,y):
    chord=cdist(distances(x),distances(y))
    return 2*EARTH_M*np.arcsin(np.minimum(1.,chord/(2*EARTH_M)))


def build(chips,day,xy,n,study_xy):
    d=arc(xy,xy)
    adj=(d<=RADIUS_M)&(day[:,None]!=day)
    count,lab=connected_components(csr_matrix(adj.astype("i1")),directed=False)
    rows=[]
    for site in range(count):
        take=lab==site
        nd=len(set(day[take]))
        rows.append((nd,int(take.sum()),float(d[take][:,take].max())))
    datecount=np.array([a for a,_,_ in rows])
    raw=np.ones(n)
    for chip in set(chips):
        sites=lab[chips==chip]
        raw[chip]=np.mean(1./datecount[sites])
    hist=Counter(a for a,_,_ in rows)
    reps=datecount[lab]>1
    if all(x==1 for x in datecount):assert np.all(raw==1)
    stats=dict(nonship_events=len(chips),negative_chips=len(set(chips)),site_groups=count,
               sites_by_number_observed_dates=dict(sorted(hist.items())),
               sites_present_multiple_dates=int((datecount>1).sum()),events_at_cross_date_sites=int(reps.sum()),
               sites_with_multiple_same_date_events=int(sum(n>k for k,n,_ in rows)),
               maximum_site_diameter_m=max(r[2] for r in rows),sites_wider_than_link_radius=int(sum(w>RADIUS_M for _,_,w in rows)),
               affected_negative_chips=int((raw<1).sum()),raw_weight_range=[float(raw.min()),float(raw.max())],
               by_date={d:dict(nonship_events=int((day==d).sum()),events_at_cross_date_sites=int(((day==d)&reps).sum()),
                               distinct_sites=len(set(lab[day==d]))) for d in sorted(set(day))})
    # This masks later population only after training weights are computed.
    nearby=arc(study_xy,xy).min(axis=1)<=RADIUS_M
    return raw,nearby,stats


def run(data):
    cache=data/HERE.name
    cache.mkdir(exist_ok=True,parents=True)
    base=data/"native_rd_crop_classification/derived/cohort.npz"
    extra=data/"native_rd_bag_expansion/derived/extra.npz"
    with np.load(base) as z,np.load(extra) as ex:
        train,cal,late,far=partitions(z)
        day=np.r_[z["day"],ex["day"]]
        y=np.r_[z["y"],ex["y"]]
        key=np.r_[z["key"],ex["key"]]
        target_xy=np.column_stack((z["lat"],z["lon"]))
        fp=z["day"]
        extra_xy=ex["event_latlon"]
    n0=len(fp); is_early=np.isin(day,DAYS[:5])
    upstream=read(ROOT/"engineering_local/train_val_event_map.json")["events_by_product"]
    events=[];kept_ids=set()
    for i in np.flatnonzero(is_early):
        xml=ET.parse(ROOT/f"intake_local/full_labels/train/DB_OPENSAR_VD_{key[i]}.xml")
        prod=xml.findtext("SARData/SARProduct")
        assert prod.split("_")[5][:8]==day[i]
        objs=xml.findall(".//List_of_ships/Ship")
        assert len(objs)==1 if i<n0 else len(objs)>1
        bag=[]
        for o in objs:
            c=o.find("Centroid_Position")
            xy=tuple(float(c.findtext(t)) for t in ("Latitude","Longitude"))
            rec=upstream[prod][f"{xy[0]:.7f},{xy[1]:.7f}"]
            assert rec["confidence"] in ("MEDIUM","HIGH") and rec["is_vessel"] is not None
            ev=(day[i],rec["detect_id"])
            assert ev not in kept_ids
            kept_ids.add(ev)
            bag.append(int(rec["is_vessel"]))
            events.append((i,day[i],*xy,int(rec["is_vessel"])))
            if i<n0:assert np.array_equal(target_xy[i],xy)
        assert int(any(bag))==y[i]
    cid=np.array([x[0] for x in events]);ed=np.array([x[1] for x in events])
    coords=np.array([[x[2],x[3]] for x in events]);cls=np.array([x[4] for x in events])
    def ordered(a):return a[np.lexsort((a[:,1],a[:,0]))]
    assert np.array_equal(ordered(extra_xy),ordered(coords[cid>=n0]))
    output={};audit={}
    for pool,allowed in (("single",cid<n0),("expanded",np.ones_like(cid,dtype=bool))):
        eligible=allowed&(y[cid]==0)
        assert not cls[eligible].any()
        raw,close,stats=build(cid[eligible],ed[eligible],coords[eligible],len(y),target_xy)
        stats["later_within_200m"]={who:int(np.sum(close&late&(y[:n0]==v))) for who,v in [("ship",1),("nonship",0)]}
        stats["later_outside_200m"]={who:int(np.sum(~close&late&(y[:n0]==v))) for who,v in [("ship",1),("nonship",0)]}
        output[pool+"_raw"]=raw
        output[pool+"_close"]=close
        audit[pool]=stats
    strict=far&(arc(target_xy,extra_xy).min(axis=1)>=2100)
    assert np.array_equal(strict,np.load(data/"native_rd_bag_expansion/derived/far_all_training_events.npy"))
    output["strict_far"]=strict
    np.savez_compressed(cache/"weights.npz",**output)
    put(HERE/"geography.json",dict(link_radius_m=RADIUS_M,negative_only_fit_records=True,fit_image_pools=audit,
        total_distinct_fit_events=len(kept_ids),expanded_strict_far_count=int(strict.sum())))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    run(p.parse_args().data)

