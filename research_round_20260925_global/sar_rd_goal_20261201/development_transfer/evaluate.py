"""Apply the previously selected thresholds to one additional development acquisition."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from shapely.geometry import shape
from shapely.prepared import prep

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from score_ground import curve, geocode, mark_scene, metrics, reference_by_product


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def main(a):
    features = load(a.water)["features"]
    if len(features)!=1:
        raise ValueError("Expected exactly one development acquisition")
    water = features[0]
    scene = water["properties"]["product"]
    area = water["properties"]["area_km2"]
    regs = {scene:prep(shape(water["geometry"]))}
    chips = load(a.footprints)["features"]
    pieces = {str(f["properties"]["id"]):prep(shape(f["geometry"])) for f in chips}
    if len(pieces)!=a.count or len(chips)!=a.count:
        raise ValueError("Registered footprint count mismatch")
    truth = reference_by_product(a.source,regs)[scene]
    roles = Counter(role for role,_ in truth)
    out = dict(split="additional_development_acquisition", product=scene, area_km2=area, charts=a.count,
               reference_roles=dict(roles), operational_false_alert_density=None, independent_final_test="unscored",
               upstream_table=a.source.name, water=a.water.name, models={})
    for model, path, ref in (("early94",a.early,"early_ne.json"),("ssdd",a.ssdd,"ssdd_ne.json")):
        params = SimpleNamespace(validation=a.measurements,safe=a.safe,predictions=path,format="projected")
        geo = geocode(params,regs,pieces,expected_charts=a.count)
        marks, merged = mark_scene(truth,geo[scene])
        anchor = load(a.root/"early_disjoint"/ref)
        stats = {}
        for key in ("best_budget","first80"):
            prior = anchor[key]
            if prior:
                t = prior["threshold"]
                counts = Counter(kind for s, kind in marks if s>=t)
                stats[key] = metrics(counts,roles["ship"],area,t) if area else None
        points=curve(marks,roles["ship"],area) if area else []
        first=next((p for p in points if p["recall"] is not None and p["recall"]>=.8),None)
        out["models"][model] = dict(locked_on_previous_two=stats,
                                     exploratory_first80=first,
                                     lowest_emitted=points[-1] if points else None,
                                     cross_chart_merges_full_sweep=merged)
    a.out.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("root","water","source","footprints","measurements","safe","early","ssdd","out"):
        p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--count",type=int,required=True)
    main(p.parse_args())
