"""Cross-check independent center and box detections on the same projected RD-only input."""
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.prepared import prep

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"tools_local"))
from score_ground import curve,geocode,mark_scene,metrics,reference_by_product
from focused_ceiling.score import select

DAYS=("20200706","20200719","20200724","20200824","20200910")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")


def score_inputs(centers, boxes):
    tree=cKDTree(np.asarray([p for _,p,_ in boxes]).reshape(-1,3))
    neighbors=tree.query_ball_point(np.asarray([p for _,p,_ in centers]).reshape(-1,3),100)
    return [(float(np.sqrt(s*max(boxes[j][0] for j in js))),p,k) for (s,p,k),js in zip(centers,neighbors) if js]


def prepare(day):
    folder=OUT/"private"/day
    folder.mkdir(parents=True,exist_ok=True)
    if day in DAYS[:2]:
        geometry=ROOT/"third_development_footprint/additional"/day/"private"
        signal=ROOT/"third_development_signal/additional"/day/"private"
        boxes=ROOT/"rolling_proposals/expanded"/day/"private/zero100.json"
    else:
        geometry=signal=ROOT/"later_acquisitions"/day/"private"
        boxes=geometry/"base_zero100.json"
    rotated={}
    for idx,entry in read(boxes).items():
        a=np.array(entry["boxes"],dtype=float).reshape(-1,4)
        # Model box centers are image-edge coordinates spanning [0,512].
        rotated[idx]=dict(scores=entry["scores"],boxes=(512-a[:,[2,3,0,1]]).tolist())
    control=folder/"rotated.json"
    control.write_text(json.dumps(rotated,separators=(",",":")),encoding="utf8")
    water,=read(geometry/"water_ne.geojson")["features"]
    scene=water["properties"]["product"]
    regions={scene:prep(shape(water["geometry"]))}
    pieces={r["properties"]["id"]:prep(shape(r["geometry"])) for r in read(geometry/"searchable.geojson")["features"]}
    signals={}
    for name,path in (("heatmap",ROOT/"heatmap_transfer/private"/day/"rd_to_rd.json"),("box",boxes),("rotated",control)):
        args=SimpleNamespace(validation=signal/"native",safe=ROOT/"engineering_local/safe_annotations",
                             predictions=path,format="projected")
        signals[name]=geocode(args,regions,pieces,len(pieces)).get(scene,[])
    return reference_by_product(geometry/"source.csv",regions)[scene],water["properties"]["area_km2"],signals


def choose(marks,n,area):
    points=curve(marks,n,area)
    cuts=select(points)
    best=max(points,key=lambda p:(2*p["tp"]/max(1,2*p["tp"]+p["fn"]+p["fp"]),p["threshold"]),default=None)
    cuts["best_f1"]=best["threshold"] if best else None
    return cuts


def run():
    thresholds={}
    rows={}
    merged_marks={}
    for day in DAYS:
        truth,area,src=prepare(day)
        n=sum(role=="ship" for role,_ in truth)
        rows[day]=dict(ships=n,area_km2=area,models={})
        for name,calls in (("heatmap",src["heatmap"]),("box",src["box"]),("agreement",score_inputs(src["heatmap"],src["box"])),
                           ("rotated_agreement",score_inputs(src["heatmap"],src["rotated"]))):
            marks,_=mark_scene(truth,calls)
            if day==DAYS[0]:
                thresholds[name]=choose(marks,n,area)
            points={}
            for k,cut in thresholds[name].items():
                points[k]=metrics(Counter(role for s,role in marks if s>=cut),n,area,cut) if cut is not None else None
            rows[day]["models"][name]=dict(centers_before_cross_chart_merge=len(calls),points=points)
            if day not in DAYS[:2]:
                merged_marks.setdefault(name,[]).extend(marks)
        check=read(ROOT/"heatmap_transfer"/("score_"+day+".json"))["paths"]["rd_to_rd"]["working_points"]
        for key,orig in check.items():
            ours=rows[day]["models"]["heatmap"]["points"][key]
            if (ours is None)!=(orig is None) or ours and any(ours[f]!=orig[f] for f in ("tp","fp","threshold","breakdown")):
                raise ValueError("Single heatmap baseline changed")
        print(day,flush=True)
    n=sum(rows[d]["ships"] for d in DAYS[2:])
    a=sum(rows[d]["area_km2"] for d in DAYS[2:])
    pooled={}
    for model,marks in merged_marks.items():
        pts=curve(marks,n,a)
        oracle=select(pts)
        out={key:metrics(Counter(role for s,role in marks if s>=cut),n,a,cut) if cut is not None else None
             for key,cut in thresholds[model].items()}
        for key,cut in oracle.items():
            out["retrospective_"+key]=next((p for p in pts if p["threshold"]==cut),None)
        pooled[model]=out
    save(OUT/"result.json",dict(thresholds=thresholds,dates=rows,later=dict(ships=n,area_km2=a,models=pooled)))


if __name__=="__main__":
    run()
