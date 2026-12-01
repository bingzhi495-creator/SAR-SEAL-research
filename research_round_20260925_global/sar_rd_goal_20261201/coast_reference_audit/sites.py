"""Recover anonymous evaluation point categories for a fixed-score coastline sensitivity study."""
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/"tools_local"))
from pyproj import Transformer
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import shape
from shapely.ops import transform
from shapely.prepared import prep

sys.path.insert(0,str(BASE))
from score_ground import geocode, mark_scene, reference_by_product

DAYS=("20200511","20200514","20200706","20200719")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def latlon(pos):
    x,y,z=pos
    return float(np.rad2deg(np.arctan2(y,x))),float(np.rad2deg(np.arctan2(z,np.hypot(x,y))))


def retained(calls):
    calls=sorted(calls,key=lambda r:-r[0])
    tree=cKDTree(np.asarray([row[1] for row in calls]).reshape(-1,3))
    merged=set()
    for j,(score,pt,chip) in enumerate(calls):
        if j in merged:
            continue
        yield score,pt
        merged.update(k for k in tree.query_ball_point(pt,75) if k>j and calls[k][2]!=chip)


def sites(root,day):
    sub=Path() if day==DAYS[0] else Path("additional")/day
    fp=root/"third_development_footprint"/sub/"private"
    native=root/"third_development_signal"/sub/"private/native"
    w=read(fp/"water_ne.geojson")["features"][0]
    scene=w["properties"]["product"]
    sea=shape(w["geometry"])
    regions={scene:prep(sea)}
    pieces={str(f["properties"]["id"]):prep(shape(f["geometry"])) for f in read(fp/"searchable.geojson")["features"]}
    truth=reference_by_product(fp/"source.csv",regions)[scene]
    args=SimpleNamespace(validation=native,safe=root/"engineering_local/safe_annotations",
                         predictions=root/"early_dual_transfer/private"/day/"dual.json",format="projected")
    calls=geocode(args,regions,pieces,expected_charts=len(pieces))[scene]
    points=[(*latlon(p),"reference_"+role) for role,p in truth]
    official=read(root/f"early_dual_transfer/{day}.json")["coasts"]["ne"]["models"]["dual"]
    for key in ("first80","best_budget"):
        actual=official[key]["pooled"]
        selected=[r for r in calls if r[0]>=actual["threshold"]]
        marks,_=mark_scene(truth,selected)
        kept=list(retained(selected))
        if [p[0] for p in kept]!=[m[0] for m in marks] or Counter(t for _,t in marks)!=actual["breakdown"]:
            raise ValueError("Geographic labels must exactly reproduce the locked counts")
        points.extend((*latlon(p),key+"_"+tag) for (_,p),(_,tag) in zip(kept,marks))
    to_m=Transformer.from_crs(4326,6933,always_xy=True).transform
    to_ll=Transformer.from_crs(6933,4326,always_xy=True).transform
    geom=transform(to_m,sea)
    xmin,ymin,xmax,ymax=geom.bounds
    step=200
    axis=lambda a,b:np.arange(np.floor(a/step)*step+step/2,b,step)
    x,y=np.meshgrid(axis(xmin,xmax),axis(ymin,ymax))
    shapely.prepare(geom)
    inside=shapely.contains_xy(geom,x,y)
    lon,lat=to_ll(x[inside],y[inside])
    points.extend((a,b,"area_grid") for a,b in zip(lon,lat))
    return points
