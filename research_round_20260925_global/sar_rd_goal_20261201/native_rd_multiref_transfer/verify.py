"""Independently check all new window labels, geography, ensemble decisions and aggregate confusion."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.distance import cdist
from shapely.geometry import Polygon
from shapely.ops import transform
import torch

from admit import HERE,ROOT,DATES,read,save,Transformer
from score import LOCK,load_model
from study import catalogue


def point_inside(xy,c):
    # Ray crossings plus point-on-edge for the covers convention used by the production rule.
    inside=np.zeros(len(xy),bool);touch=np.zeros(len(xy),bool)
    for a,b in zip(c,np.roll(c,-1,axis=0)):
        dx,dy=b-a
        delta=xy-a
        cross=dx*delta[:,1]-dy*delta[:,0]
        touch |= (abs(cross)<1.e-13)&(delta[:,0]*(xy[:,0]-b[0])<=0)&(delta[:,1]*(xy[:,1]-b[1])<=0)
        if dy:
            active=(a[1]>xy[:,1])!=(b[1]>xy[:,1])
            inside ^= active & (xy[:,0] < dx*(xy[:,1]-a[1])/dy+a[0])
    return inside|touch


def main(data):
    cache=data/HERE.name;torch.set_num_threads(2)
    with np.load(cache/"cohort.npz") as z:
        key,days,pos,neg,x=(z[k] for k in ("key","day","ships","nonships","x"))
    with np.load(cache/"predictions.npz") as z:scores,flags=z["scores"],z["flag"]
    with np.load(data/"native_rd_crop_classification/derived/cohort.npz") as z:
        oldkeys,oldday=(z[k][np.isin(z["day"],DATES)] for k in ("key","day"))
    rows=read(ROOT/"chart_detection/charts_private/train/index_private.json")
    source={str(r["patch"]):r["objects"] for r in rows}
    old_events={(d,o["id"]) for k,d in zip(oldkeys,oldday) for o in source[k]}
    assert len(old_events)==len(oldkeys)==154
    history,_=catalogue()
    tree,roles,hd,_=history;xyz=tree.data
    d=cdist(xyz,xyz)
    valid=(~((d<=200)&(roles[None,:]!="nonship")).any(1))&(sum(((d<=200)&(roles[None,:]=="nonship")&(hd[None,:]==day)).any(1).astype(int) for day in set(hd))>=2)
    vv=xyz[valid]
    pts=np.rad2deg(np.column_stack([np.arctan2(vv[:,1],vv[:,0]),np.arctan2(vv[:,2],np.hypot(vv[:,0],vv[:,1]))]))
    nets,_=load_model(data/"native_rd_bag_sar_transfer/derived","expanded")
    tr=Transformer.from_crs(4326,3035,always_xy=True)
    polygons={};events=set();err=0.;indflag=[]
    for k in [*oldkeys,*key]:
        xml=ET.parse(ROOT/f"intake_local/full_labels/train/DB_OPENSAR_VD_{k}.xml").getroot()
        c=xml.find("ProcessingData/Corner_Coord")
        quad=np.column_stack([np.fromstring(c.findtext(v),sep=" ") for v in ("Longitude","Latitude")])
        polygons[k]=transform(tr.transform,Polygon(quad))
        if k in oldkeys:continue
        ref=source[k]
        idx,=np.flatnonzero(key==k)
        assert len(ref)>=2 and all(o["confidence"] in ("HIGH","MEDIUM") and o["is_vessel"] is not None for o in ref)
        assert sum(o["is_vessel"] for o in ref)==pos[idx] and sum(not o["is_vessel"] for o in ref)==neg[idx]
        ids={(days[idx],o["id"]) for o in ref}
        assert len(ids)==len(ref) and not ids&old_events and not ids&events
        events.update(ids)
        flagged=point_inside(pts,quad).any()
        assert flagged==flags[idx]
        indflag.append(flagged)
        inp=torch.tensor(x[idx][None,None])
        with torch.no_grad():sc=np.mean([float(net(inp).sigmoid()[0]) for net in nets])
        err=max(err,abs(sc-scores[idx]))
        assert (sc>=LOCK)==(scores[idx]>=LOCK)
    assert err<3e-5 and np.array_equal(indflag,flags)
    area=Counter();pairs=Counter();overlaps_old=set()
    for i,k in enumerate(key):
        for label,kset in [("other_new",key[:i][days[:i]==days[i]]),("original",oldkeys[oldday==days[i]])]:
            for other in kset:
                ar=polygons[k].intersection(polygons[other]).area
                if ar>1.:
                    pairs[label]+=1
                    area[label]+=ar
                    if label=="original":overlaps_old.add(k)
    counts=read(HERE/"results.json")["results"]
    models={"image_only":scores>=LOCK,"history_only":~flags,"image_and_history":(~flags)&(scores>=LOCK)}
    gen=0
    for d,compositions in counts.items():
        dm=np.ones(len(key),bool) if d=="pooled" else days==d
        for klass,table in compositions.items():
            cm={"all":np.ones(len(key),bool),"ship_only":neg==0,"mixed":(pos>0)&(neg>0),"nonship_only":pos==0}[klass]
            for region,row in table.items():
                m=dm&cm&{"all":np.ones(len(key),bool),"flagged_footprint":flags,"unflagged_footprint":~flags}[region]
                assert (int(pos[m].sum()),int(neg[m].sum()))==(row["reference_ship_events"],row["reference_nonship_events"])
                for key_model,p in models.items():
                    cells=Counter((bool(a>0),bool(b)) for a,b in zip(pos[m],p[m]))
                    val=row["arms"][key_model]
                    assert [val[k] for k in ("tp","fp","tn","fn")]==[cells[k] for k in [(True,True),(False,True),(False,False),(True,False)]]
                    gen+=1
    disjoint=~np.isin(key,list(overlaps_old))
    sensitivity={k:dict(positive=int((pos[disjoint]>0).sum()),negative=int((pos[disjoint]==0).sum()),
            tp=int((disjoint&(pos>0)&v).sum()),fp=int((disjoint&(pos==0)&v).sum())) for k,v in models.items()}
    save(HERE/"verification.json",dict(independently_recounted_combinations=gen,recomputed_new_windows=len(key),
        new_source_event_ids=len(events),old_source_event_ids=len(old_events),shared_source_event_ids=0,
        independent_footprint_rule_all_agree=True,all_individual_ensemble_classes_agree=True,
        individual_vs_batch_score_max_difference=err,same_day_footprint_overlap_pairs_over_1m2=dict(pairs),
        summed_pair_intersection_m2=dict(area),exclude_same_day_geographic_overlap_with_old=sensitivity,
        projection="EPSG:3035, alternative to EPSG:6933 admission"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    main(p.parse_args().data)

