"""Score only registered thresholds and keep different dates, masks and geographic strata explicit."""
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from shapely.geometry import shape
from shapely.ops import transform, unary_union
from shapely.prepared import prep

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/"tools_local"))
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"third_development_footprint"))
from admit import load, save, safe_coverage
from make_searchable_sea import TO_METERS
from score_ground import geocode, mark_scene, metrics, reference_by_product


def evaluate(date, mask, thresholds, subtract=None):
    folder=OUT/date/"private"
    selection=load(folder/"selection.json")
    scene=selection["product"]
    w,=load(folder/("water_"+mask+".geojson"))["features"]
    sea=shape(w["geometry"])
    sea=sea.difference(subtract) if subtract is not None else sea
    area=transform(TO_METERS,sea).area/1e6 if subtract is not None else w["properties"]["area_km2"]
    regions={scene:prep(sea)}
    records=reference_by_product(folder/"source.csv",regions)[scene]
    roles=Counter(role for role,_ in records)
    pieces={r["properties"]["id"]:prep(shape(r["geometry"])) for r in load(folder/"searchable.geojson")["features"]}
    a=SimpleNamespace(validation=folder/"native",safe=ROOT/"engineering_local/safe_annotations",
                      predictions=folder/"base_zero100.json",format="projected")
    calls=geocode(a,regions,pieces,len(selection["chart_ids"])).get(scene,[])
    marks,_=mark_scene(records,calls)
    points={key:metrics(Counter(k for s,k in marks if s>=cut),roles["ship"],area,cut) for key,cut in thresholds.items()}
    return dict(area_km2=area,reference_counts=dict(roles),working_points=points)


def pool(rows, thresholds):
    area=sum(r["area_km2"] for r in rows)
    roles=sum((Counter(r["reference_counts"]) for r in rows),Counter())
    out={}
    for name,cut in thresholds.items():
        counts=sum((Counter(r["working_points"][name]["breakdown"]) for r in rows),Counter())
        out[name]=metrics(counts,roles["ship"],area,cut)
        assert out[name]["tp"]==sum(r["working_points"][name]["tp"] for r in rows)
        assert out[name]["fp"]==sum(r["working_points"][name]["fp"] for r in rows)
    return dict(area_km2=area,reference_counts=dict(roles),working_points=out)


def main():
    admission=load(OUT/"admission.json")
    thresholds=admission["locked_scores"]
    scans={r["date"]:{} for r in admission["cohorts"]}
    extras={}
    review=load(ROOT/"rolling_origin/geometry_summary.json")
    prior=unary_union([safe_coverage(s) for s in review["accepted_products"]])
    pooled={}
    for mask in ("ne","gshhg"):
        for date,rows in scans.items():
            rows[mask]=evaluate(date,mask,thresholds)
        pooled[mask]=pool([v[mask] for v in scans.values()],thresholds)
        extras[mask]=evaluate("20200824",mask,thresholds,subtract=prior)
    save(OUT/"scores.json",dict(dates=scans,pooled=pooled,aug24_outside_training_full_acquisitions=extras,
                                independent_final_confirmation=None,reviewed_operational_false_alert_density=None))


if __name__=="__main__":
    main()
