"""Calibrate on July 6, then apply those thresholds to July 19 for all equal-budget draws."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from shapely.geometry import shape
from shapely.prepared import prep

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from score_ground import curve, geocode, mark_scene, metrics, reference_by_product


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def geometry(date,mask):
    fp=ROOT/"third_development_footprint/additional"/date/"private"
    parts=read(fp/"searchable.geojson")["features"]
    pieces={str(f["properties"]["id"]):prep(shape(f["geometry"])) for f in parts}
    water=read(fp/f"water_{mask}.geojson")["features"][0]
    scene=water["properties"]["product"]
    region={scene:prep(shape(water["geometry"]))}
    truth=reference_by_product(fp/"source.csv",region)[scene]
    return pieces,scene,region,truth,water["properties"]["area_km2"]


def mark(date,pred,geom):
    pieces,scene,region,truth,area=geom
    native=ROOT/"third_development_signal/additional"/date/"private/native"
    args=SimpleNamespace(validation=native,safe=ROOT/"engineering_local/safe_annotations",format="projected",predictions=pred)
    calls=geocode(args,region,pieces,expected_charts=len(pieces))[scene]
    marks,_=mark_scene(truth,calls)
    return marks,sum(role=="ship" for role,_ in truth),area


def fixed(marks,n,area,t):
    return metrics(Counter(k for z,k in marks if z>=t),n,area,t) if t is not None else None


def run(stage):
    names=sorted(read(OUT/"selection.json"))
    fold=stage=="calibrate"
    date="20200706" if fold else "20200719"
    threshold_path=OUT/"thresholds.json"
    thresholds={} if fold else read(threshold_path)
    out={}
    for mask in ("ne","gshhg"):
        geom=geometry(date,mask)
        out[mask]={}
        for name in names:
            marks,n,area=mark(date,OUT/"private"/name/f"{date}.json",geom)
            pts=curve(marks,n,area)
            if fold and mask=="ne":
                first=next((p for p in pts if p["recall"]>=.8),None)
                feasible=[p for p in pts if p["precision"] is not None and p["precision"]>=.90 and p["fp_per_1000_km2"]<=1]
                strict=max(feasible,key=lambda p:(p["recall"],p["threshold"])) if feasible else None
                thresholds[name]={k:p["threshold"] if p else None for k,p in (("first80",first),("strict",strict))}
            out[mask][name]={"workpoints":{k:fixed(marks,n,area,t) for k,t in thresholds[name].items()},
                             "area_km2":area,"reference_ships":n,"full_candidate_matches":sum(k=="tp" for _,k in marks)}
    if fold:
        threshold_path.write_text(json.dumps(thresholds,indent=2)+"\n",encoding="utf8")
    (OUT/f"{stage}.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("calibrate","apply"))
    run(p.parse_args().stage)
