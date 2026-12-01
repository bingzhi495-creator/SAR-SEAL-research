"""Calibrate counts without source events; score the fixed student once on the later development pass."""
from collections import Counter
from itertools import groupby
from types import SimpleNamespace
import argparse
import sys

import numpy as np
from shapely.geometry import Point,shape
from shapely.prepared import prep

from prepare import ROOT,LOCAL,OUT,TRAIN,TEST,paths,read,save
sys.path.insert(0,str(ROOT/"denmark_sar_teacher/private/geodeps"))
from affine import Affine
from pyproj import Transformer
sys.path.insert(0,str(ROOT))
from score_ground import curve,geocode,mark_scene,metrics,reference_by_product

MODELS=("aligned","disjoint","source_student","original_box")


def load_geometry(day):
    fp,signals,_=paths(day)
    w,=read(fp/"water_ne.geojson")["features"]
    scene=w["properties"]["product"]
    area=w["properties"]["area_km2"]
    regions={scene:prep(shape(w["geometry"]))}
    pieces={str(r["properties"]["id"]):prep(shape(r["geometry"])) for r in read(fp/"searchable.geojson")["features"]}
    return fp,signals,scene,area,regions,pieces


def teacher_budget(region):
    public=ROOT/"teacher_cohort_overlap/private"/TRAIN/"official"
    info=read(public/"image.json")
    with np.load(public/"source_components.npz",allow_pickle=False) as q:
        sel=q["classified"]
        x,y=q["x"][sel],q["y"][sel]
    east,north=Affine(*info["affine"])*(x+.5,y+.5)
    lo,la=Transformer.from_crs(info["epsg"],4326,always_xy=True).transform(east,north)
    return sum(region.covers(Point(i,j)) for i,j in zip(lo,la))


def calls(day,name,signals,regions,pieces):
    if name=="source_student":
        file=ROOT/"heatmap_transfer/private"/day/"focused_to_rd.json"
    elif name=="original_box":
        file=(ROOT/"rolling_proposals/expanded"/day/"private/zero100.json") if day==TRAIN else signals/"base_zero100.json"
    else:
        file=LOCAL/day/(name+".json")
    args=SimpleNamespace(validation=signals/"native",safe=ROOT/"engineering_local/safe_annotations",predictions=file,format="projected")
    values=geocode(args,regions,pieces,len(pieces))
    return values.get(next(iter(regions)),[])


def calibrate():
    _,signal,scene,area,regions,pieces=load_geometry(TRAIN)
    budget=teacher_budget(regions[scene])
    out=dict(date=TRAIN,area_km2=area,charts=len(pieces),teacher_alert_count=budget,source_event_reference_read=False,models={})
    assert budget>0
    for name in MODELS:
        points=calls(TRAIN,name,signal,regions,pieces)
        marks,merged=mark_scene([],points)
        assert all(kind=="unmatched" for _,kind in marks)
        counts=Counter(s for s,_ in marks)
        threshold=np.nextafter(max(counts),np.inf)
        n=0
        for score,count in sorted(counts.items(),reverse=True):
            if n+count>budget:
                break
            threshold=score
            n+=count
        out["models"][name]=dict(threshold=threshold,retained_ground_calls=n,available_after_cross_chart_merges=len(marks),
                                 cross_chart_merges=merged)
    file=OUT/"locked_thresholds.json"
    if file.exists() and read(file)!=out:
        raise ValueError("Replayed source-only thresholds differ")
    save(file,out)


def score_test():
    cuts=read(OUT/"locked_thresholds.json")
    fp,signal,scene,area,regions,pieces=load_geometry(TEST)
    truth=reference_by_product(fp/"source.csv",regions)[scene]
    ref=Counter(k for k,_ in truth)
    out=dict(date=TEST,area_km2=area,charts=len(pieces),reference_counts=dict(ref),
             ground_association_m=200,cross_chart_merge_m=75,locked_source_teacher_count=cuts["teacher_alert_count"],
             scene_previously_examined_in_other_experiments=True,operational_false_alarm_density=None,models={})
    assert (len(pieces),ref["ship"])==(379,154)
    for name in MODELS:
        points=calls(TEST,name,signal,regions,pieces)
        marks,merged=mark_scene(truth,points)
        series=curve(marks,ref["ship"],area)
        cut=cuts["models"][name]["threshold"]
        selected=metrics(Counter(k for v,k in marks if v>=cut),ref["ship"],area,cut)
        budget=next((z for z in series if z["recall"]>=.8),None)
        recall=0
        ap=0.
        for z in series:
            if z["tp"]>recall:
                ap+=(z["tp"]-recall)/ref["ship"]*z["precision"]
            recall=z["tp"]
        out["models"][name]=dict(locked_source_alarm_count=selected,geographic_event_average_precision=ap,
                                 first_reaches_80pct_recall_posthoc=budget,all_candidates=series[-1],
                                 sea_calls_before_75m_merge=len(points),cross_chart_merges=merged)
    save(OUT/"score_20200724.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("calibrate","test"))
    args=p.parse_args()
    (calibrate if args.phase=="calibrate" else score_test)()
