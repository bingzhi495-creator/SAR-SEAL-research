"""Thresholds from one historical calibration pass, then geographic one-to-one scoring on specified passes."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

from shapely.geometry import shape
from shapely.prepared import prep

from scan import DAYS, DOMAINS, LOCAL, OUT, ROOT, paths, read, save

sys.path.insert(0,str(ROOT))
from score_ground import curve, geocode, mark_scene, metrics, reference_by_product


def f1(p):
    return 2*p["tp"]/max(1,2*p["tp"]+p["fp"]+p["fn"])


def choose(series):
    first = next((p for p in series if p["recall"]>=.8),None)
    eligible = [p for p in series if p["precision"] is not None and p["precision"]>=.9 and p["fp_per_1000_km2"]<=1]
    strict = max(eligible,key=lambda p:(p["recall"],p["threshold"])) if eligible else None
    best = max(series,key=lambda p:(f1(p),p["threshold"])) if series else None
    return {name:p["threshold"] if p is not None else None
            for name,p in (("first80",first),("best_budget",strict),("best_f1",best))}


def at_cut(marks, ships, area, cut):
    if cut is None:
        return None
    selected = Counter(kind for s,kind in marks if s>=cut)
    point = metrics(selected,ships,area,cut)
    point["f1"] = f1(point)
    return point


def run(day, source_only=False):
    calibration = day==DAYS[0] and not source_only
    cut_path = OUT/"thresholds.json"
    cuts = {} if calibration else read(cut_path)
    footprint,signal,_ = paths(day)
    water, = read(footprint/"water_ne.geojson")["features"]
    scene = water["properties"]["product"]
    area = water["properties"]["area_km2"]
    regions = {scene:prep(shape(water["geometry"]))}
    pieces = {str(r["properties"]["id"]):prep(shape(r["geometry"])) for r in read(footprint/"searchable.geojson")["features"]}
    events = reference_by_product(footprint/"source.csv",regions)[scene]
    roles = Counter(role for role,_ in events)
    result = dict(date=day,calibration=calibration,area_km2=area,reference_counts=dict(roles),charts=len(pieces),paths={})
    for target in DOMAINS:
        for source in DOMAINS:
            name = source+"_to_"+target
            if source_only and name!="focused_to_rd":
                continue
            args = SimpleNamespace(validation=signal/"native",safe=ROOT/"engineering_local/safe_annotations",
                predictions=LOCAL/day/(name+".json"),format="focused" if target=="focused" else "projected")
            calls = geocode(args,regions,pieces,len(pieces)).get(scene,[])
            marks,merged = mark_scene(events,calls)
            if calibration:
                cuts[name] = choose(curve(marks,roles["ship"],area))
            key = "focused_to_focused" if source_only else name
            result["paths"][name] = dict(water_centers_before_merge=len(calls),cross_chart_merges=merged,
                working_points={k:at_cut(marks,roles["ship"],area,c) for k,c in cuts[key].items()},
                all_candidates=at_cut(marks,roles["ship"],area,0.))
    if calibration:
        if cut_path.exists() and read(cut_path)!=cuts:
            raise ValueError("Replayed calibration thresholds changed")
        save(cut_path,cuts)
    prefix = "source_only_" if source_only else "score_"
    if source_only:
        result["calibration_domain"]="focused only"
    save(OUT/(prefix+day+".json"),result)
    print(day,roles["ship"],area,flush=True)


def pool(source_only=False):
    prefix = "source_only_" if source_only else "score_"
    days = [read(OUT/(prefix+day+".json")) for day in DAYS[2:]]
    cuts = read(OUT/"thresholds.json")
    if source_only:
        cuts = {"focused_to_rd":cuts["focused_to_focused"]}
    area = sum(day["area_km2"] for day in days)
    roles = sum((Counter(day["reference_counts"]) for day in days),Counter())
    out = dict(dates=DAYS[2:],charts=sum(d["charts"] for d in days),area_km2=area,reference_counts=dict(roles),paths={})
    for name,working in cuts.items():
        out["paths"][name]={}
        for key,cut in working.items():
            if cut is None:
                out["paths"][name][key]=None
                continue
            parts = [d["paths"][name]["working_points"][key] for d in days]
            counts = sum((Counter(p["breakdown"]) for p in parts),Counter())
            point = metrics(counts,roles["ship"],area,cut)
            point["f1"]=f1(point)
            if point["tp"]!=sum(p["tp"] for p in parts) or point["fp"]!=sum(p["fp"] for p in parts):
                raise ValueError("Scene counts did not sum")
            out["paths"][name][key]=point
    save(OUT/("source_only_pool.json" if source_only else "pool.json"),out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("days",nargs="+",choices=(*DAYS,"pool"))
    p.add_argument("--source-only",action="store_true")
    args=p.parse_args()
    for day in args.days:
        if day=="pool":
            pool(args.source_only)
        else:
            run(day,args.source_only)
