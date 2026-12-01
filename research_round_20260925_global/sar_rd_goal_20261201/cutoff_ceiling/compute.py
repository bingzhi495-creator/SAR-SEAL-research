"""Evaluate count upper bounds for any monotone per-date cutoff on the actual five detection outputs."""
from collections import Counter
from itertools import groupby
from math import ceil, floor
from pathlib import Path
import sys
from types import SimpleNamespace

from shapely.geometry import shape
from shapely.prepared import prep

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"third_development_footprint"))
from admit import load,save
from score_ground import geocode, mark_scene, metrics, reference_by_product

MODELS=("focused_vh","vh","vv","dual","paired")


def frontier(marks):
    counts=Counter()
    by_tp={0:0}
    for _,rows in groupby(sorted(marks,key=lambda p:-p[0]),key=lambda p:p[0]):
        counts.update(role for _,role in rows)
        fp=counts["unmatched"]+counts["explicit_nonship"]+counts["duplicate"]
        by_tp.setdefault(counts["tp"],fp)
    return by_tp


def merge(a,b):
    result={}
    for nt,errors in a.items():
        for mt,extra in b.items():
            total=nt+mt
            result[total]=min(result.get(total,float("inf")),errors+extra)
    return result


def best(rows, n, allowed):
    count,errors=max(((t,f) for t,f in rows.items() if f<=allowed and t>=9*f),key=lambda p:(p[0],-p[1]))
    feasible=[(f,t) for t,f in rows.items() if t>=ceil(.8*n)]
    min_err,first_count=min(feasible) if feasible else (None,None)
    return dict(max_tp_with_both_budgets=count,fp_at_maximum=errors,
                recall_with_both_budgets=count/n,minimum_fp_at_80pct=min_err,tp_at_minimum_fp=first_count)


def verify(marks, threshold, official):
    actual=Counter(k for v,k in marks if v>=threshold)
    if actual!=Counter(official["breakdown"]):
        raise ValueError("Published working point differs from candidate list")


def run(mask, history=None):
    dates=[v["date"] for v in load(ROOT/"later_acquisitions/admission.json")["cohorts"]]
    old=load(ROOT/"later_acquisitions/scores.json")["dates"]
    other=load(ROOT/"later_polar_transfer/results.json")[mask]["by_date"]
    all_rows={m:[] for m in MODELS}
    separate={m:{0:0} for m in MODELS}
    hybrid={0:0}
    total=0
    area=0.
    checks=0
    transferred={m:{} for m in MODELS}
    for day in dates:
        source=ROOT/"later_acquisitions"/day/"private"
        selection=load(source/"selection.json")
        scene=selection["product"]
        sea,=load(source/("water_"+mask+".geojson"))["features"]
        region={scene:prep(shape(sea["geometry"]))}
        pieces={p["properties"]["id"]:prep(shape(p["geometry"])) for p in load(source/"searchable.geojson")["features"]}
        truth=reference_by_product(source/"source.csv",region)[scene]
        total+=sum(k=="ship" for k,_ in truth)
        area+=sea["properties"]["area_km2"]
        day_choices={}
        for m in MODELS:
            path=source/"base_zero100.json" if m=="focused_vh" else ROOT/"later_polar_transfer/private"/day/(m+".json")
            args=SimpleNamespace(validation=source/"native",safe=ROOT/"engineering_local/safe_annotations",
                                 format="projected",predictions=path)
            calls=geocode(args,region,pieces,expected_charts=len(selection["chart_ids"])).get(scene,[])
            marks,_=mark_scene(truth,calls)
            published=old[day][mask]["working_points"] if m=="focused_vh" else other[day]["models"][m]["workpoints"]
            for point in published.values():
                if point is not None:
                    verify(marks,point["threshold"],point)
                    checks+=1
            if history is not None:
                from historical_revisit.evaluate import eligible
                removed=eligible(history.lookup([p for _,p,_ in calls]),2)
                marks,_=mark_scene(truth,[r for r,omit in zip(calls,removed) if not omit])
                for key,p in published.items():
                    if p is not None:
                        cutoff=p["threshold"]
                        group=transferred[m].setdefault(key,{"threshold":cutoff,"counts":Counter()})
                        assert group["threshold"]==cutoff
                        group["counts"].update(role for value,role in marks if value>=cutoff)
            local=frontier(marks)
            for t,f in local.items():
                day_choices[t]=min(day_choices.get(t,float("inf")),f)
            all_rows[m].extend(marks)
            separate[m]=merge(separate[m],local)
        hybrid=merge(hybrid,day_choices)
    cap=floor(area/1000)
    result={m:dict(common_cut=best(frontier(all_rows[m]),total,cap),
                   independent_cuts=best(separate[m],total,cap)) for m in MODELS}
    report=dict(effective_km2=area,ships=total,needed_tp=ceil(.8*total),allowed_fp=cap,
                verified_fixed_operating_points=checks,models=result,
                any_of_five_models_and_any_cut_each_date=best(hybrid,total,cap))
    if history is not None:
        report["transferred_workpoints"]={m:{k:metrics(v["counts"],total,area,v["threshold"])
            for k,v in points.items()} for m,points in transferred.items()}
    return report


if __name__=="__main__":
    # Whole tied groups must stay together; an empty detection set remains an allowed choice.
    assert frontier([(.5,"tp"),(.5,"unmatched"),(.4,"tp")])=={0:0,1:1,2:1}
    assert merge({0:0,2:1},{0:0,1:2,2:4})=={0:0,1:2,2:1,3:3,4:5}
    save(OUT/"bounds.json",{m:run(m) for m in ("ne","gshhg")})
