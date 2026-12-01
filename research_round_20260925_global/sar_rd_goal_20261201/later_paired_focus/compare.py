"""Compare the same measured ships and predictions with the input as the sole change."""
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.prepared import prep

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"tools_local"))
from focused_ceiling.score import select
from score_ground import curve, geocode, mark_scene, metrics, reference_by_product


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def ranked_ships(events, calls):
    order = sorted(calls, key=lambda c: -c[0])
    tree = cKDTree(np.asarray([p for _,p,_ in order]).reshape(-1,3))
    truth = cKDTree([p for _,p in events])
    matches = {}
    suppressed = set()
    for i,(score,position,chip) in enumerate(order):
        if i in suppressed:
            continue
        suppressed.update(j for j in tree.query_ball_point(position,75) if j>i and order[j][2]!=chip)
        nearby = sorted(truth.query_ball_point(position,200),key=lambda j:np.linalg.norm(position-events[j][1]))
        matched = next((j for j in nearby if events[j][0]=="ship" and j not in matches),None)
        if matched is not None:
            matches[matched] = score
    return matches


def evaluate(day, coast, rd_cuts, focus_cuts, pooled_labels=None):
    calibration = day=="20200706"
    base = (ROOT/"third_development_footprint/additional" if calibration else ROOT/"later_acquisitions")/day/"private"
    signal = ROOT/"third_development_signal/additional"/day/"private" if calibration else base
    water, = read(base/f"water_{coast}.geojson")["features"]
    roster = read(base/"selection.json")
    scene = roster["product"]
    regions = {scene:prep(shape(water["geometry"]))}
    pieces = {r["properties"]["id"]:prep(shape(r["geometry"])) for r in read(base/"searchable.geojson")["features"]}
    events = reference_by_product(base/"source.csv",regions)[scene]
    total = sum(r=="ship" for r,_ in events)
    area = water["properties"]["area_km2"]
    files = {"slc":OUT/"private"/day/"focused.json"}
    if not calibration:
        files["rd"] = base/"base_zero100.json"
    rows = {}
    hit_sets = {}
    for kind, path in files.items():
        args = SimpleNamespace(validation=signal/"native", safe=ROOT/"engineering_local/safe_annotations",
                               predictions=path, format="projected")
        calls = geocode(args,regions,pieces,len(roster["chart_ids"])).get(scene,[])
        marks,_ = mark_scene(events,calls)
        if pooled_labels is not None:
            pooled_labels[kind].extend(marks)
        hits = ranked_ships(events,calls)
        if calibration:
            focus_cuts = select(curve(marks,total,area))
        rows[kind] = {}
        hit_sets[kind] = {}
        for tag,cuts in (("common_rd",rd_cuts),("july06_focused",focus_cuts)):
            if tag=="july06_focused" and kind=="rd":
                continue
            for name,cut in cuts.items():
                key = tag+"_"+name
                if cut is None:
                    rows[kind][key] = None
                    continue
                counts = Counter(label for score,label in marks if score>=cut)
                selected = {j for j,score in hits.items() if score>=cut}
                if len(selected)!=counts["tp"]:
                    raise ValueError("Reference identities disagree with the primary scorer")
                rows[kind][key] = metrics(counts,total,area,cut)
                hit_sets[kind][key] = selected
    overlap = {}
    if not calibration:
        for name in rd_cuts:
            rd = hit_sets["rd"]["common_rd_"+name]
            slc = hit_sets["slc"]["common_rd_"+name]
            overlap[name] = dict(both=len(rd&slc),rd_only=len(rd-slc),slc_only=len(slc-rd),neither=total-len(rd|slc))
    return dict(ships=total,area_km2=area,domains=rows,common_cut_overlap=overlap), focus_cuts


def run():
    admission = read(ROOT/"later_acquisitions/admission.json")
    rd_cuts = admission["locked_scores"]
    calibration,focus_cuts = evaluate("20200706","ne",rd_cuts,{})
    old = read(ROOT/"later_acquisitions/scores.json")
    dates = {}
    pooled = {}
    for coast in ("ne","gshhg"):
        population = 0
        area = 0.
        counts = {}
        overlaps = {}
        pooled_labels = {"rd":[],"slc":[]}
        for group in admission["cohorts"]:
            day = group["date"]
            row,_ = evaluate(day,coast,rd_cuts,focus_cuts,pooled_labels)
            dates.setdefault(day,{})[coast] = row
            for name in rd_cuts:
                if row["domains"]["rd"]["common_rd_"+name]!=old["dates"][day][coast]["working_points"][name]:
                    raise ValueError("Previous RD counts did not reproduce")
                overlaps.setdefault(name,Counter()).update(row["common_cut_overlap"][name])
            for kind, values in row["domains"].items():
                for name,point in values.items():
                    if point is not None:
                        counts.setdefault((kind,name,point["threshold"]),Counter()).update(point["breakdown"])
            population += row["ships"]
            area += row["area_km2"]
        combined = {}
        for (kind,name,cut),n in counts.items():
            combined.setdefault(kind,{})[name] = metrics(n,population,area,cut)
        hindsight={}
        for kind,marks in pooled_labels.items():
            series=curve(marks,population,area)
            selected=select(series)
            hindsight[kind]={label:next((p for p in series if p["threshold"]==cut),None) for label,cut in selected.items()}
        pooled[coast] = dict(ships=population,area_km2=area,domains=combined,common_cut_overlap=overlaps,
                             retrospective_single_threshold=hindsight)
    result = dict(rd_thresholds=rd_cuts,focused_thresholds=focus_cuts,calibration=calibration,dates=dates,pooled=pooled)
    (OUT/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
