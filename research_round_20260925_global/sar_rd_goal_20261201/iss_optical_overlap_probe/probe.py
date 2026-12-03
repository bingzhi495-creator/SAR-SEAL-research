"""Check selected open Sentinel-1 IW acquisition clocks against JSC public image polygons."""
import json
import math
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests
from shapely.geometry import Polygon, box
from shapely.validation import make_valid

from tiles import ring_polygon, tile, tile_point

# Geographically separate, previously selected coast candidates. No optical
# results were used to choose these radar products.
CASES = {
    "20200523T154930": "Cyprus",
    "20221006T051943": "Northern Adriatic",
    "20221025T161527": "Aegean",
    "20230627T034427": "Northern Red Sea",
    "20231120T114600": "Gulf of Honduras",
    "20240813T220557": "Northwestern Borneo",
}
ZOOM = 7
PER_TILE_LIMIT = 135_000
MAX_TILES = 32
TILE_LIMIT_OVERRIDES = {
    (7,67,46):160_478,
    (7,68,47):259_188,
    (7,72,49):242_068,
    (7,75,52):702_933,
    (7,76,51):416_427,
    (7,76,52):346_904,
}


def time(raw):
    return datetime.strptime(raw, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def coordinates(x,y,z):
    return x*360./(1<<z)-180., math.degrees(math.atan(math.sinh(math.pi*(1-2*y/(1<<z)))))


def intersecting_tiles(poly, z):
    w,s,e,n=poly.bounds
    x0,y0=tile_point(w,n,z)
    x1,y1=tile_point(e,s,z)
    for x in range(math.floor(x0),math.floor(x1)+1):
        for y in range(math.floor(y0),math.floor(y1)+1):
            w,n=coordinates(x,y,z)
            e,s=coordinates(x+1,y+1,z)
            if box(w,s,e,n).intersects(poly):
                yield z,x,y


def scope(root):
    rows={k:v for f in sorted(root.glob("cmr[0-9]*.json")) for k,v in json.loads(f.read_text()).items()}
    scenes={}
    for t, coast in CASES.items():
        ((name,row),)=[(k,v) for k,v in rows.items() if "_"+t+"_" in k and "_IW_RAW_" in k]
        tokens=name.split("_")
        raw_start,raw_end=[x for x in tokens if len(x)==15 and x[8]=="T"][:2]
        begin,end=time(raw_start),time(raw_end)
        poly=make_valid(Polygon(max(row["points"],key=len)))
        scenes[name]=(coast,begin,end,poly,list(intersecting_tiles(poly,ZOOM)))
    return scenes


def pull(one):
    try:
        return one,tile(*one,TILE_LIMIT_OVERRIDES.get(one,PER_TILE_LIMIT))
    except (OSError,ValueError) as exc:
        return one,({"exception":type(exc).__name__,"bytes":0},[])


def controlled():
    z,x,y=8,70,103
    status,layers=tile(z,x,y,PER_TILE_LIMIT)
    target="ISS073-E-1020067"
    seen=None
    for _,extent,features in layers:
        for p,kind,g in features:
            if p.get("MRF")==target and kind==3:
                polygon=ring_polygon(g,z,x,y,extent)
                stamp=datetime.fromtimestamp(p["epoch_time"],timezone.utc)
                seen={"id":target,"utc":stamp.isoformat(),"date_agrees":p["timestamp"]==stamp.date().isoformat(),
                      "valid_nonempty_polygon":polygon.is_valid and not polygon.is_empty}
                break
    if seen is None or not seen["date_agrees"] or not seen["valid_nonempty_polygon"]:
        raise ValueError("NASA imagery payload control failed")
    return dict(status,zoom=8,tile=[x,y],dataset=seen)


def verify_photo(record):
    mission,roll,frame=record["id"].split("-")
    url="https://eol.jsc.nasa.gov/SearchPhotos/photo.pl"
    with requests.Session() as sess:
        sess.trust_env=False
        sess.auth=lambda req:req
        with sess.get(url,params={"mission":mission,"roll":roll,"frame":frame},stream=True,
                      headers={"Accept-Encoding":"identity"},timeout=(5,14)) as r:
            data=r.raw.read(100_001)
            status=r.status_code
    if status!=200 or len(data)>100_000:
        raise ValueError("Photo detail page failed its access bound")
    timestamp=datetime.fromisoformat(record["utc"]).strftime("%H:%M:%S")
    times=re.findall(r"\b\d\d:\d\d:\d\d\b",data.decode("utf-8","replace"))
    return {"photo_id":record["id"],"status":status,"bytes":len(data),
            "same_clock":timestamp in times}


def compare(scene, result):
    coast,start,end,poly,tiles=scene
    candidates={}
    for key in tiles:
        z,x,y=key
        for _,extent,features in result[key][1]:
            for props,kind,geom in features:
                if kind!=3 or "MRF" not in props or "epoch_time" not in props:
                    continue
                photo_id=props["MRF"]
                instant=datetime.fromtimestamp(props["epoch_time"],timezone.utc)
                gap=max(0.,(start-instant).total_seconds(),(instant-end).total_seconds())
                if gap>86400:
                    continue
                shape=ring_polygon(geom,z,x,y,extent)
                if shape is None or poly.intersection(shape).area<=0:
                    continue
                candidates[photo_id]={"id":photo_id,"utc":instant.isoformat(),"gap_s":gap,
                                      "avg_map_resolution_m":props.get("spatial_resolution"),
                                      "preliminary_nominal_footprint_only":True}
    return {"coast":coast,"raw_begin":start.isoformat(),"raw_end":end.isoformat(),
            "tiles":[list(k) for k in tiles],
            "photo_nominal_intersections_24h":len(candidates),
            "photo_nominal_intersections_180s":sum(v["gap_s"]<=180 for v in candidates.values()),
            "nearest_nominal_intersection_in_24h": min(candidates.values(), key=lambda v: v["gap_s"],default=None)}


def main():
    root=Path(sys.argv[1])
    cases=scope(root)
    keys=sorted(set().union(*(v[4] for v in cases.values())))
    if len(keys)>MAX_TILES:
        raise ValueError("Tile count would exceed the fixed download bound")
    with ThreadPoolExecutor(6) as pool:
        pending=pool.submit(controlled)
        result=dict(pool.map(pull,keys))
        control=pending.result()
    doc={"image_map_url":"https://eol.jsc.nasa.gov/ExplorePhotos/",
         "tile_endpoint":"https://eol.jsc.nasa.gov/images/MapTiles/footprints_pbf_drop_dense/{z}/{x}/{y}.pbf",
         "scope":"Filtered published GIS subset and source-catalogue mother footprint. No optical pixels were retrieved.",
         "zoom":ZOOM,"per_tile_default_ceiling_bytes":PER_TILE_LIMIT,
         "larger_tile_byte_ceilings":{"/".join(str(i) for i in k):v for k,v in TILE_LIMIT_OVERRIDES.items()},
         "control":control,
         "tiles":{"/".join(str(i) for i in k):h for k,(h,_) in result.items()},
         "scenes":{k:compare(v,result) for k,v in cases.items()}}
    pages=[control["dataset"]]+[v["nearest_nominal_intersection_in_24h"] for v in doc["scenes"].values()
                                if v["nearest_nominal_intersection_in_24h"] is not None]
    with ThreadPoolExecutor(4) as pool:
        doc["photo_detail_control"]=list(pool.map(verify_photo,pages))
    dest=Path(__file__).with_name("receipt.json")
    dest.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps({"tiles":len(keys),"bytes":sum(h["bytes"] for h,_ in result.values()),
                      "incomplete_tiles":{"/".join(str(i) for i in k):h for k,(h,_) in result.items()
                                          if h.get("status")!=200 or h.get("truncated",False)},
                      "scenes":doc["scenes"]}))


if __name__=="__main__":
    main()
