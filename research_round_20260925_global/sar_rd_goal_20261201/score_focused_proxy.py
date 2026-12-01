"""Public-reference validation proxy on cartographic water; never used on test."""
import argparse
from collections import Counter
import json
import io
from pathlib import Path
import tarfile
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, shape
from shapely.strtree import STRtree
import shapefile
import zstandard


def earth(lat, lon):
    a,b=np.deg2rad([lat,lon])
    return np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])*6371008.8


def locate(row, col, coords):
    y,x=(row-1)/511,(col-1)/511
    return np.array([(1-x)*(1-y),x*(1-y),x*y,(1-x)*y])@coords


def heads(rows):
    pts=np.stack([v[1] for v in rows]) if rows else np.empty((0,3))
    return cKDTree(pts)


def evaluate(args):
    source=json.loads(args.source.read_text(encoding="utf-8"))["events_by_product"]
    detections=json.loads(args.detections.read_text(encoding="utf-8"))
    footprint=json.loads(args.footprints.read_text(encoding="utf-8"))
    exposure=footprint["splits"]["val"]["cartographic_water_sum_km2"]
    with shapefile.Reader(str(args.land)) as sh:
        land=STRtree([shape(v.__geo_interface__) for v in sh.iterShapes()])
    def water(lat,lon):
        return len(land.query(Point(lon,lat),predicate="intersects"))==0
    gt, predictions, residuals={},{},[]
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(args.labels.read_bytes())) as stream, tarfile.open(fileobj=stream,mode="r|") as ar:
        for item in ar:
            if not item.isfile() or not item.name.endswith(".xml"): continue
            tree=ET.fromstring(ar.extractfile(item).read())
            scene=tree.findtext("SARData/SARProduct"); idx=Path(item.name).stem.split("_")[-1]
            co=tree.find("ProcessingData/Corner_Coord")
            corners=np.array([[float(x) for x in co.findtext(k).split()] for k in ("Latitude","Longitude")]).T
            truth=gt.setdefault(scene,{})
            for ob in tree.findall(".//List_of_ships/Ship"):
                c=ob.find("Centroid_Position")
                lat,lon=[float(c.findtext(k)) for k in ("Latitude","Longitude")]
                geo=locate(float(c.findtext("Scene_Line")),float(c.findtext("Scene_Sample")),corners)
                residuals.append(float(np.linalg.norm(earth(*geo)-earth(lat,lon))))
                if not water(lat,lon):continue
                e=source[scene][f"{lat:.7f},{lon:.7f}"]
                state=("ignore" if e["confidence"] not in ("HIGH","MEDIUM") or e["is_vessel"] is None
                       else "ship" if e["is_vessel"] else "nonship")
                truth[e["detect_id"]]=(state,earth(lat,lon))
            if idx not in detections:raise ValueError("Unscanned validation patch "+idx)
            rows=predictions.setdefault(scene,[])
            for score,(x0,y0,x1,y1) in zip(detections[idx]["scores"],detections[idx]["boxes"]):
                lat,lon=locate((y0+y1)/2+1,(x0+x1)/2+1,corners)
                if water(lat,lon): rows.append((score,earth(lat,lon),idx))
    marks=[]; counts=Counter()
    for scene,events in gt.items():
        g=list(events.values()); gtree=heads(g); used=set()
        pp=sorted(predictions[scene],key=lambda x:-x[0]); ptree=heads(pp); suppressed=set()
        for j,(score,where,idx) in enumerate(pp):
            if j in suppressed:continue
            for other in ptree.query_ball_point(where,75):
                if pp[other][2]!=idx and other>j:suppressed.add(other)
            nearby=sorted(gtree.query_ball_point(where,200),key=lambda k:np.linalg.norm(g[k][1]-where))
            hit=next((k for k in nearby if k not in used and g[k][0]=="ship"),None)
            if hit is not None: used.add(hit); marks.append((score,1,0))
            elif any(g[k][0]=="ship" for k in nearby):marks.append((score,0,1))
            elif any(g[k][0]=="ignore" for k in nearby):counts["ignored_predictions"]+=1
            else:marks.append((score,0,1))
        counts.update(e[0] for e in g)
        counts["merged_cross_patch"]+=len(suppressed)
    pts=[];tp=fp=0
    for score,group in __import__("itertools").groupby(sorted(marks,key=lambda v:-v[0]),lambda v:v[0]):
        for _,t,f in group: tp+=t;fp+=f
        pts.append(dict(threshold=score,tp=tp,fp=fp,fn=counts["ship"]-tp,precision=tp/(tp+fp),
                        recall=tp/counts["ship"],alerts_per_1000km2=1000*fp/exposure))
    at80=next((p for p in pts if p["recall"]>=.8),None)
    feasible=[p for p in pts if p["precision"]>=.9 and p["alerts_per_1000km2"]<=1]
    out={"scope":"focused image system, val only, operational comparator; coarse cartographic mask; benchmark unmatched = FP; uncalibrated border/valid pixels",
         "threshold_search":"validation only","mapping_residual_m_p50_p95_max":np.percentile(residuals,[50,95,100]).tolist(),
         "counts":dict(counts),"area_km2":exposure,"first_recall80":at80,"max_recall_with_precision_and_area_budget":max(feasible,key=lambda x:x["recall"]) if feasible else None,
         "max_seen_recall":max((p["recall"] for p in pts),default=0)}
    args.out.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8"); print(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","detections","footprints","land","labels","out"):p.add_argument("--"+name,required=True,type=Path)
    evaluate(p.parse_args())
