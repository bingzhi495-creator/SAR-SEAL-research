"""Transfer a focused-image operating count using only unlabeled calibrated-domain predictions."""
import argparse
from collections import Counter
from itertools import groupby
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

from shapely.geometry import shape
from shapely.prepared import prep

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"tools_local"))
from score_ground import geocode,mark_scene,metrics

DAYS=("20200706","20200719","20200724","20200824","20200910")
MODELS=("unadapted","aligned","mismatched")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def data(day):
    base=(ROOT/"third_development_footprint/additional" if day in DAYS[:2] else ROOT/"later_acquisitions")/day/"private"
    sig=ROOT/"third_development_signal/additional"/day/"private" if day in DAYS[:2] else base
    water,=read(base/"water_ne.geojson")["features"]
    scene=water["properties"]["product"]
    areas={scene:prep(shape(water["geometry"]))}
    pieces={s["properties"]["id"]:prep(shape(s["geometry"])) for s in read(base/"searchable.geojson")["features"]}
    def calls(model):
        if model in ("focused","unadapted","rd_supervised"):
            fname={"focused":"focused_to_focused","unadapted":"focused_to_rd","rd_supervised":"rd_to_rd"}[model]
            file=ROOT/"heatmap_transfer/private"/day/(fname+".json")
        else:
            file=ROOT/"unsupervised_heatmap_bridge/private"/day/(model+".json")
        args=SimpleNamespace(validation=sig/"native",safe=ROOT/"engineering_local/safe_annotations",predictions=file,format="projected")
        return geocode(args,areas,pieces,len(pieces)).get(scene,[])
    return calls,areas,base,scene,water["properties"]["area_km2"]


def sorted_scores(calls):
    # An empty reference tree performs exactly the original cross-chart merge; every surviving call is unlabeled.
    marks,_=mark_scene([],calls)
    return sorted((s for s,_ in marks),reverse=True)


def cutoff(scores,budget):
    accepted=0
    value=None
    for score,items in groupby(scores):
        size=sum(1 for _ in items)
        if accepted+size>budget:
            break
        accepted+=size
        value=score
    return dict(threshold=value,calibration_calls=accepted)


def calibrate():
    source=read(ROOT/"heatmap_transfer/thresholds.json")["focused_to_focused"]
    calls,_,_,_,area=data(DAYS[0])
    baseline=sorted_scores(calls("focused"))
    targets={k:sum(s>=cut for s in baseline) for k,cut in source.items() if cut is not None}
    locks={}
    for model in MODELS:
        scores=sorted_scores(calls(model))
        locks[model]={k:cutoff(scores,n) for k,n in targets.items()}
        if any(v["calibration_calls"]>targets[k] for k,v in locks[model].items()):
            raise ValueError("Exceeded the focused count")
    return dict(date=DAYS[0],area_km2=area,source_thresholds=source,source_counts=targets,rd_counts_and_thresholds=locks,
                rd_object_labels_read=False)


def evaluate():
    from score_ground import reference_by_product
    lock=read(OUT/"thresholds.json")
    rows={}
    pools={m:{t:Counter() for t in lock["source_counts"]} for m in MODELS}
    pooled_marks={m:[] for m in (*MODELS,"rd_supervised")}
    total=0
    extent=0.
    for day in DAYS:
        calls,areas,base,scene,area=data(day)
        events=reference_by_product(base/"source.csv",areas)[scene]
        n=sum(t=="ship" for t,_ in events)
        rows[day]=dict(ships=n,area_km2=area,models={})
        for model in MODELS:
            marks,_=mark_scene(events,calls(model))
            if day in DAYS[2:]:
                pooled_marks[model].extend(marks)
            info={}
            for name,r in lock["rd_counts_and_thresholds"][model].items():
                cut=r["threshold"]
                counts=Counter(role for s,role in marks if s>=(cut if cut is not None else math.inf))
                if day==DAYS[0] and sum(counts.values())!=r["calibration_calls"]:
                    raise ValueError("Unlabeled count did not reproduce after scoring")
                info[name]=metrics(counts,n,area,cut)
                if day in DAYS[2:]:
                    pools[model][name].update(counts)
            rows[day]["models"][model]=info
        if day in DAYS[2:]:
            supervised,_=mark_scene(events,calls("rd_supervised"))
            pooled_marks["rd_supervised"].extend(supervised)
            total+=n
            extent+=area
    combined={m:{t:metrics(c,total,extent,lock["rd_counts_and_thresholds"][m][t]["threshold"])
                 for t,c in tiers.items()} for m,tiers in pools.items()}
    from score_ground import curve
    ceiling={}
    for model,marks in pooled_marks.items():
        points=curve(marks,total,extent)
        first=next((p for p in points if p["recall"]>=.8),None)
        eligible=[p for p in points if p["precision"] is not None and p["precision"]>=.9 and p["fp_per_1000_km2"]<=1]
        best=max(eligible,key=lambda p:(p["tp"],p["threshold"]),default=None)
        ceiling[model]=dict(at_least_80_percent=first,within_precision_and_area=best)
    return dict(dates=rows,later=dict(ships=total,area_km2=extent,models=combined,retrospective_single_threshold=ceiling),final_confirmation=None)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("calibrate","score"))
    phase=parser.parse_args().phase
    file=OUT/("thresholds.json" if phase=="calibrate" else "result.json")
    ans=calibrate() if phase=="calibrate" else evaluate()
    if phase=="calibrate" and file.exists() and read(file)!=ans:
        raise ValueError("Unlabeled calibration no longer reproduces")
    file.write_text(json.dumps(ans,indent=2,allow_nan=False)+"\n",encoding="utf8")
