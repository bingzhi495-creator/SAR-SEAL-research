"""Recount unique source events, inspect all same-day intersections, and recompute paired ranks."""
import argparse
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
import numpy as np
from shapely.geometry import Polygon


def main(study,cohort,extra,scores,far,far_all,results,output):
    sys.path.insert(0,str(study/"denmark_sar_teacher/private/geodeps"))
    from pyproj import Transformer
    project=Transformer.from_crs(4326,3035,always_xy=True)
    source=json.loads((study/"chart_detection/charts_private/train/index_private.json").read_text(encoding="utf-8"))
    label={str(r["patch"]):r["objects"] for r in source}
    r=json.loads(results.read_text(encoding="utf-8"))["results"]
    with np.load(cohort,allow_pickle=False) as z,np.load(extra,allow_pickle=False) as e,np.load(scores,allow_pickle=False) as pred:
        day,y,sw=z["day"],z["y"],z["swath"]
        orig=[(k,d,v,"old") for k,d,v in zip(z["key"][day<"20200701"],day[day<"20200701"],y[day<"20200701"])]
        add=[(k,d,v,"new") for k,d,v in zip(e["key"],e["day"],e["y"])]
        polygons=[];old_ids=set();new_ids=set();new_negative=set();new_negative_in_pure=set()
        for key,date,target,kind in orig+add:
            objs=label[key]
            assert all(o["is_vessel"] is not None and o["confidence"] in ("MEDIUM","HIGH") for o in objs)
            assert any(o["is_vessel"] for o in objs)==target
            ev={(date,a["id"]) for a in objs}
            assert len(ev)==len(objs)
            if kind=="new":
                assert len(ev)>=2 and not ev&new_ids and not ev&old_ids
                new_ids.update(ev)
                for row in objs:
                    if not row["is_vessel"]:
                        event=(date,row["id"]);new_negative.add(event)
                        if not target:new_negative_in_pure.add(event)
            else:
                assert len(ev)==1 and not ev&old_ids
                old_ids.update(ev)
            p=study/f"intake_local/full_labels/train/DB_OPENSAR_VD_{key}.xml"
            c=ET.parse(p).getroot().find("ProcessingData/Corner_Coord")
            lon,lat=[np.fromstring(c.findtext(k),sep=" ") for k in ["Longitude","Latitude"]]
            x0,y0=project.transform(lon,lat)
            polygons.append((date,kind,Polygon(zip(x0,y0))))
        q={"old_new":[],"new_new":[]}
        for i,(d,kind,p) in enumerate(polygons):
            if kind!="new":continue
            for d2,k2,b in polygons[:i]:
                if d2==d:q[k2+"_new"].append(p.intersection(b).area)
        checks=0;worst=0.
        masks={"later":day>="20200724","later_far":np.load(far),"far_all_training_events":np.load(far_all)}
        masks.update({d:day==d for d in sorted(set(day[masks["later"]]))})
        for name,score in pred.items():
            sc=score.astype("f8");cal=np.isin(day,["20200706","20200719"])
            threshold=max([np.nextafter(sc[cal].max(),np.inf),*sorted(set(sc[cal]),reverse=True)],
                key=lambda t: (sc[cal&(y==1)]>=t).mean()+(sc[cal&(y==0)]<t).mean())
            assert threshold==r[name]["calibrated_cut"]
            for group,mask in masks.items():
                a,b=np.flatnonzero(mask&(y==1)),np.flatnonzero(mask&(y==0))
                comparable=(day[a,None]==day[b])&(sw[a,None]==sw[b])
                cmp=(sc[a,None]-sc[b])[comparable]
                prior=r[name]["stratified"][group]
                assert prior["within_pairs"]==len(cmp)
                if len(cmp):
                    val=((cmp>0).sum()+.5*(cmp==0).sum())/len(cmp)
                    worst=max(worst,abs(val-prior["auc_pair_weighted"]))
                branch=r[name]["groups"][group];alert=sc[mask]>=threshold;true=y[mask].astype(bool)
                assert [branch[k] for k in ["tp","fp","fn","tn"]]==[(alert&true).sum(),(alert&~true).sum(),(~alert&true).sum(),(~alert&~true).sum()]
                checks+=1
    assert worst<1.e-12 and len(new_ids)==671 and len(new_negative)==280 and len(new_negative_in_pure)==158
    output.write_text(json.dumps(dict(unique_old_instances=len(old_ids),new_distinct_events=len(new_ids),
        new_distinct_nonship_events=len(new_negative),new_distinct_nonships_in_pure_nonship_bags=len(new_negative_in_pure),
        same_day_epsg3035_intersections={k:dict(checked_pairs=len(a),above_1m2=int((np.array(a)>1).sum()),
            max_intersection_m2=max(a)) for k,a in q.items()},
        reference_groups_and_confusion_checks=checks,max_stratified_auc_difference=worst),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ["study","cohort","extra","scores","far","far-all","results","output"]:
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();main(a.study,a.cohort,a.extra,a.scores,a.far,a.far_all,a.results,a.output)
