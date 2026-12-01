"""Scan RD charts without labels, then assess locked source thresholds and separately calibrated RD thresholds."""
import argparse
from collections import Counter
from itertools import groupby
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch
from shapely.geometry import shape
from shapely.prepared import prep

from distill import Heatmap, LOCAL, OUT, ROOT, normalize, read, save, source_weights
from scan import DAYS, centers, paths
sys.path.insert(0,str(ROOT))

NAMES = ("unadapted","aligned","mismatched","rd_supervised")


@torch.inference_mode()
def scan_day(day):
    torch.set_num_threads(2)
    footprint,_,folders = paths(day)
    keys = sorted(read(footprint/"selection.json")["chart_ids"],key=int)
    models = {"unadapted":source_weights().eval().cuda()}
    for name in ("aligned","mismatched"):
        model = Heatmap().eval()
        model.load_state_dict(torch.load(LOCAL/(name+".pt"),map_location="cpu",weights_only=True))
        models[name]=model.cuda()
    predictions={name:{} for name in models}
    for i in range(0,len(keys),6):
        batch=keys[i:i+6]
        imgs=torch.from_numpy(np.stack([normalize(folders["rd"]/(k+".npy")) for k in batch])[:,None]).cuda()
        for name,model in models.items():
            p=model(imgs).sigmoid()
            for k,s in zip(batch,(p[:,0]*(1-p[:,1])).cpu().numpy()):
                predictions[name][k]=centers(s)
    previous=ROOT/"heatmap_transfer/private"/day/"focused_to_rd.json"
    if predictions["unadapted"]!=read(previous):
        raise ValueError("Unadapted blind predictions did not exactly reproduce the earlier scan")
    folder=LOCAL/day
    folder.mkdir(exist_ok=True)
    for name in ("aligned","mismatched"):
        (folder/(name+".json")).write_text(json.dumps(predictions[name],separators=(",",":"),allow_nan=False),encoding="utf8")
    out={name:dict(charts=len(pr),candidates=sum(len(v["scores"]) for v in pr.values())) for name,pr in predictions.items()}
    save(OUT/("scan_"+day+".json"),dict(unadapted_exact_prediction_replay=True,counts=out))
    print("scan",day,flush=True)


def predicted(day,name):
    old = ROOT/"heatmap_transfer/private"/day
    if name=="unadapted":
        return old/"focused_to_rd.json"
    if name=="rd_supervised":
        return old/"rd_to_rd.json"
    return LOCAL/day/(name+".json")


def evaluate_day(day):
    from score import at_cut, choose
    from score_ground import curve, geocode, mark_scene, reference_by_product
    source_cuts=read(ROOT/"heatmap_transfer/thresholds.json")["focused_to_focused"]
    saved=OUT/"rd_thresholds.json"
    fitting=day==DAYS[0]
    rd_cuts={} if fitting else read(saved)
    fp,signal,_=paths(day)
    w,=read(fp/"water_ne.geojson")["features"]
    scene=w["properties"]["product"]
    area=w["properties"]["area_km2"]
    regions={scene:prep(shape(w["geometry"]))}
    pieces={str(r["properties"]["id"]):prep(shape(r["geometry"])) for r in read(fp/"searchable.geojson")["features"]}
    truth=reference_by_product(fp/"source.csv",regions)[scene]
    roles=Counter(r for r,_ in truth)
    result=dict(area_km2=area,charts=len(pieces),reference_counts=dict(roles),models={})
    for name in NAMES:
        a=SimpleNamespace(validation=signal/"native",safe=ROOT/"engineering_local/safe_annotations",predictions=predicted(day,name),format="projected")
        calls=geocode(a,regions,pieces,len(pieces)).get(scene,[])
        marks,merged=mark_scene(truth,calls)
        if fitting:
            rd_cuts[name]=choose(curve(marks,roles["ship"],area))
        info=dict(merged=merged,sea_calls=len(calls),all_candidates=at_cut(marks,roles["ship"],area,0.))
        for policy,cuts in (("focused_thresholds",source_cuts),("rd_thresholds",rd_cuts[name])):
            info[policy]={k:at_cut(marks,roles["ship"],area,v) for k,v in cuts.items()}
        if name in ("unadapted","rd_supervised"):
            key="focused_to_rd" if name=="unadapted" else "rd_to_rd"
            ref=read(ROOT/"heatmap_transfer"/("score_"+day+".json"))["paths"][key]
            if info["rd_thresholds"]!=ref["working_points"] or info["all_candidates"]!=ref["all_candidates"]:
                raise ValueError("Published same-domain comparison score replay differs")
        if name=="unadapted":
            control=read(ROOT/"heatmap_transfer"/("source_only_"+day+".json"))["paths"]["focused_to_rd"]["working_points"]
            if info["focused_thresholds"]!=control:
                raise ValueError("Direct source-only threshold replay differs")
        result["models"][name]=info
    if fitting:
        if saved.exists() and read(saved)!=rd_cuts:
            raise ValueError("RD calibration changed")
        save(saved,rd_cuts)
    save(OUT/("score_"+day+".json"),result)
    print("score",day,flush=True)


def pool():
    from score import f1
    from score_ground import metrics
    src=read(ROOT/"heatmap_transfer/thresholds.json")["focused_to_focused"]
    rd=read(OUT/"rd_thresholds.json")
    days=[read(OUT/("score_"+d+".json")) for d in DAYS[2:]]
    roles=sum((Counter(r["reference_counts"]) for r in days),Counter())
    area=sum(r["area_km2"] for r in days)
    result=dict(dates=DAYS[2:],charts=sum(r["charts"] for r in days),reference_counts=dict(roles),area_km2=area,models={})
    for name in NAMES:
        elem={}
        for policy,cuts in (("focused_thresholds",src),("rd_thresholds",rd[name])):
            scores={}
            for tier,cut in cuts.items():
                if cut is None:
                    scores[tier]=None
                    continue
                parts=[r["models"][name][policy][tier] for r in days]
                counts=sum((Counter(p["breakdown"]) for p in parts),Counter())
                z=metrics(counts,roles["ship"],area,cut)
                z["f1"]=f1(z)
                assert (z["tp"],z["fp"])==(sum(v["tp"] for v in parts),sum(v["fp"] for v in parts))
                scores[tier]=z
            elem[policy]=scores
        result["models"][name]=elem
    save(OUT/"pooled.json",result)


def point_average_precision(marks, ships):
    hits = false = 0
    area = 0.
    for _,group in groupby(sorted(marks,key=lambda p:-p[0]), key=lambda p:p[0]):
        labels=Counter(v for _,v in group)
        new=labels["tp"]
        hits+=new
        false+=labels["explicit_nonship"]+labels["duplicate"]+labels["unmatched"]
        if new:
            area+=(new/ships)*hits/(hits+false)
    return dict(average_precision=area,reference_ships=ships,maximum_hits=hits,final_benchmark_fp=false)


def rank_diagnostics():
    from score_ground import geocode, mark_scene, reference_by_product
    per_day,all_marks={}, {name:[] for name in NAMES}
    pooled_ships=0
    for day in DAYS:
        fp,signal,_=paths(day)
        water,=read(fp/"water_ne.geojson")["features"]
        scene=water["properties"]["product"]
        regions={scene:prep(shape(water["geometry"]))}
        pieces={str(r["properties"]["id"]):prep(shape(r["geometry"])) for r in read(fp/"searchable.geojson")["features"]}
        truth=reference_by_product(fp/"source.csv",regions)[scene]
        ships=sum(r=="ship" for r,_ in truth)
        held=day in DAYS[2:]
        if held:
            pooled_ships+=ships
        per_day[day]={}
        for name in NAMES:
            args=SimpleNamespace(validation=signal/"native",safe=ROOT/"engineering_local/safe_annotations",
                                 predictions=predicted(day,name),format="projected")
            calls=geocode(args,regions,pieces,len(pieces)).get(scene,[])
            marks,_=mark_scene(truth,calls)
            value=point_average_precision(marks,ships)
            replay=read(OUT/("score_"+day+".json"))["models"][name]["all_candidates"]
            assert value["maximum_hits"]==replay["tp"] and value["final_benchmark_fp"]==replay["fp"]
            per_day[day][name]=value
            if held:
                all_marks[name].extend(marks)
    save(OUT/"rank_diagnostics.json",dict(scope="post hoc non-interpolated geographic event AP",days=per_day,
        three_later_dates={k:point_average_precision(v,pooled_ships) for k,v in all_marks.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("scan","score","pool","rank"))
    p.add_argument("days",nargs="*")
    args=p.parse_args()
    if args.task=="pool":
        pool()
    elif args.task=="rank":
        rank_diagnostics()
    else:
        for day in args.days or DAYS:
            if day not in DAYS:
                raise ValueError("Unregistered acquisition date")
            (scan_day if args.task=="scan" else evaluate_day)(day)
