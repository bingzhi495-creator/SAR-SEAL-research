"""Audit source pretraining centre proximity to local development areas; acquisition identity is unknown."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from pyproj import Geod, Transformer
from shapely.geometry import Point,shape
from shapely.ops import transform

CENTERS_SHA="e9e5e5d3d7ba977efbc19785cb5362aee412d9c66a3864ef0fae524c5d1a94f5"
SOURCE_URL="https://drive.google.com/file/d/1RyJnGznSbMparS88BhHkXxETf0K-qYqI/view"


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("centers","water","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    a=cli.parse_args()
    if hashlib.sha256(a.centers.read_bytes()).hexdigest()!=CENTERS_SHA:
        raise ValueError("Unrecognised source coordinate list")
    source=np.loadtxt(a.centers,delimiter=",")
    if source.shape!=(251079,3) or len(np.unique(source[:,0]))!=len(source):
        raise ValueError("Unexpected source count")
    details=[]
    for feat in json.loads(a.water.read_text())["features"]:
        geom=shape(feat["geometry"]);cx,cy=geom.centroid.coords[0]
        epsg=(32600 if cy>=0 else 32700)+int((cx+180)//6)+1
        local=Transformer.from_crs(4326,epsg,always_xy=True).transform
        region=transform(local,geom)
        x,y=source[:,1],source[:,2]
        x0,y0,x1,y1=geom.bounds
        geod=Geod(ellps="WGS84")
        centroid_d=geod.inv(np.full(len(x),cx),np.full(len(x),cy),x,y)[2]
        corner_radius=max(geod.inv(cx,cy,lon,lat)[2] for lon in (x0,x1) for lat in (y0,y1))
        # Triangle inequality includes every possible footprint intersection and the nearest centre.
        close=centroid_d<=centroid_d.min()+2*corner_radius+10000
        xx,yy=local(x[close],y[close])
        distances=np.array([Point(px,py).distance(region) for px,py in zip(xx,yy)])
        details.append({"product":feat["properties"]["product"],"utm_epsg":epsg,
                        "source_centers_in_water":int((distances==0).sum()),
                        "source_centers_within_1km":int((distances<=1000).sum()),
                        "source_centers_within_1900m":int((distances<=1900).sum()),
                        "nearest_center_distance_m":float(distances.min())})
    a.out.write_text(json.dumps({"pretraining_centers":len(source),"source_url":SOURCE_URL,
                                 "source_centers_sha256":CENTERS_SHA,"scenes":details,
                                 "audit_scope":"geometric proximity; no source per-date scene association"},indent=2)+"\n",encoding="utf8")
