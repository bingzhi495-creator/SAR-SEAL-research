"""Replay the same calls after a coastline check. Keep the original reference and exposure."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import shapely
from shapely.geometry import shape
from shapely.prepared import prep
from sites import BASE, DAYS, latlon, read
from compare import LOCAL, category, get_world, rasterio, sample_proba, sample_world, tile_name
from score_ground import geocode, mark_scene, metrics, reference_by_product


def lookup(coords):
    proba=sample_proba(coords)
    world=np.zeros(len(coords),dtype=np.uint8)
    by_tile=defaultdict(list)
    for i,(x,y) in enumerate(coords):
        by_tile[tile_name(x,y)].append(i)
    for name,ids in by_tile.items():
        path=get_world(name)
        if path:
            with rasterio.open(path) as src:
                world[ids]=sample_world(src,coords[ids])
    return np.array([category(int(a),"proba")=="mapped_land" and category(int(b),"world")=="mapped_land"
                     for a,b in zip(proba,world)])


def run():
    per_day={}
    accum=defaultdict(Counter)
    thresholds=read(BASE/"early_dual_transfer/locked_thresholds.json")["dual"]
    total_area=0
    total_ships=0
    for day in DAYS:
        sub=Path() if day==DAYS[0] else Path("additional")/day
        fp=BASE/"third_development_footprint"/sub/"private"
        water=read(fp/"water_ne.geojson")["features"][0]
        area=water["properties"]["area_km2"]
        scene=water["properties"]["product"]
        regions={scene:prep(shape(water["geometry"]))}
        gshhg=shape(read(fp/"water_gshhg.geojson")["features"][0]["geometry"])
        pieces={str(f["properties"]["id"]):prep(shape(f["geometry"])) for f in read(fp/"searchable.geojson")["features"]}
        truth=reference_by_product(fp/"source.csv",regions)[scene]
        n=sum(k=="ship" for k,_ in truth)
        total_ships+=n
        total_area+=area
        args=SimpleNamespace(validation=BASE/"third_development_signal"/sub/"private/native",
                             safe=BASE/"engineering_local/safe_annotations",format="projected",
                             predictions=BASE/"early_dual_transfer/private"/day/"dual.json")
        calls=[r for r in geocode(args,regions,pieces,expected_charts=len(pieces))[scene]
               if r[0]>=min(thresholds.values())]
        coords=np.array([latlon(r[1]) for r in calls])
        land=lookup(coords)
        masks={"original":np.ones(len(calls),bool),"joint_land_omitted":~land,
               "gshhg_water":shapely.covers(gshhg,shapely.points(coords))}
        per_day[day]={}
        for name, keep in masks.items():
            selected=[r for r,flag in zip(calls,keep) if flag]
            marks,_=mark_scene(truth,selected)
            per_day[day][name]={}
            for tag,t in thresholds.items():
                cnt=Counter(k for s,k in marks if s>=t)
                point=metrics(cnt,n,area,t)
                if name=="original":
                    expected=read(BASE/f"early_dual_transfer/{day}.json")["coasts"]["ne"]["models"]["dual"][tag]["pooled"]
                    if point!=expected:
                        raise ValueError("Baseline changed during replay")
                per_day[day][name][tag]=point
                accum[name,tag].update(cnt)
    pooled={name:{tag:metrics(accum[name,tag],total_ships,total_area,t) for tag,t in thresholds.items()} for name in masks}
    result=dict(reference_ships=total_ships,area_km2=total_area,by_date=per_day,pooled=pooled,
                operational_false_alert_density=None,final_test="unscored")
    (LOCAL/"fixed_masks.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
