"""Apply frozen appearance heads on the full July cohorts and compare source identities at July 6 cutoffs."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import joblib
import numpy as np
from scipy.special import expit, logit
from shapely.geometry import shape
from shapely.prepared import prep

from appearance import geometry, projected, sample
from fit import HERE, LOCAL, ROOT, SOURCE, centers_from_boxes, read, save

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"explicit_nonship_training"))
from score_ground import curve, geocode, mark_scene, reference_by_product
from audit_effect import agreement, matched


def predict(proposal_path, date, signal, selection):
    props = read(proposal_path)
    if set(props) != set(selection["chart_ids"]):
        raise ValueError("Incomplete input charts")
    scaler, models = joblib.load(LOCAL/"heads.joblib")
    predictions = {m:{} for m in models}
    vv = ROOT/"early_dual_inputs/private/extra"/date/"vv"
    fallback, total = 0, 0
    for key, row in props.items():
        boxes = row["boxes"]
        original = np.array(row["scores"], dtype=float)
        p = projected(vv/(key+".npy"), signal/"images"/(key+".npy"))
        meta = ET.parse(signal/"native"/("DB_OPENSAR_VD_"+key+".xml")).getroot()
        if meta.findtext("SARData/SARProduct") != selection["product"]:
            raise ValueError("Wrong product geometry")
        scale, _ = geometry(meta)
        x, valid = sample(p, centers_from_boxes(boxes), scale)
        total += len(valid)
        fallback += (~valid).sum()
        for m, model in models.items():
            scores = original.copy()
            if valid.any():
                scores[valid] = expit(logit(np.clip(original[valid],1.e-8,1-1.e-8)) + model.decision_function(scaler.transform(x[valid])))
            predictions[m][key] = dict(boxes=boxes, scores=scores.tolist())
    paths = {"original":proposal_path}
    for m, pred in predictions.items():
        paths[m] = LOCAL/date/(m+".json")
        save(paths[m], pred)
    return paths, dict(charts=len(props), common_candidates=total, insufficient_local_samples_fallback=int(fallback))


def points(rows, n, area):
    series = curve(rows, n, area)
    feasible = [p for p in series if p["precision"] is not None and p["precision"] >= .9 and p["fp_per_1000_km2"] <= 1]
    best = max(feasible, key=lambda p:(p["recall"],p["threshold"])) if feasible else None
    work = dict(best_budget=best)
    for frac in (.5,.8):
        work["first"+str(round(frac*100))] = next((p for p in series if p["recall"] >= frac),None)
    return {k:(p["threshold"] if p else None) for k,p in work.items()}


def score_coast(paths, evidence, signal, coast):
    water = read(evidence/("water_"+coast+".geojson"))["features"]
    assert len(water)==1
    scene = water[0]["properties"]["product"]
    area = water[0]["properties"]["area_km2"]
    regions = {scene:prep(shape(water[0]["geometry"]))}
    pieces = {str(f["properties"]["id"]):prep(shape(f["geometry"])) for f in read(evidence/"searchable.geojson")["features"]}
    ref = reference_by_product(evidence/"source.csv",regions)
    calls = {}
    for m,p in paths.items():
        args = SimpleNamespace(predictions=p, format="projected", safe=ROOT/"engineering_local/safe_annotations",
                               validation=signal/"native")
        calls[m] = geocode(args,regions,pieces,expected_charts=len(pieces))
    return scene, area, ref, calls


def evaluate(stage):
    date = {"calibration":"20200706","target":"20200719"}[stage]
    signal = ROOT/"third_development_signal/additional"/date/"private"
    evidence = ROOT/"third_development_footprint/additional"/date/"private"
    lock = HERE/"july06_thresholds.json"
    thresholds = None if stage == "calibration" else read(lock)["models"]
    paths, roster = predict(SOURCE/(stage+"_boxes.json"), date, signal, read(evidence/"selection.json"))
    out = {}
    for coast in ("ne","gshhg"):
        scene, area, truth, calls = score_coast(paths,evidence,signal,coast)
        refs = Counter(kind for kind,_ in truth[scene])
        if thresholds is None:
            thresholds = {m:points(mark_scene(truth[scene],v[scene])[0],refs["ship"],area) for m,v in calls.items()}
            payload = dict(development_date=date, coast=coast, models=thresholds)
            if lock.exists() and read(lock) != payload:
                raise ValueError("New results conflict with already locked calibration")
            save(lock, payload)
        common = next((thresholds["local"][k] for k in ("first80","first50") if thresholds["local"][k] is not None), None)
        results, ids = {}, {}
        for m in paths:
            cuts = dict(thresholds[m],common_local=common)
            results[m], ids[m] = {}, {}
            for name, value in cuts.items():
                if value is None:
                    results[m][name] = None
                    continue
                rec, hits = matched(truth,calls[m],value,area)
                results[m][name], ids[m][name] = rec, hits
        comparisons = {name:agreement(hits,ids["external"][name]) for name,hits in ids["local"].items()
                       if name in ids["external"]}
        out[coast] = dict(area_km2=area, source_events=dict(refs), models=results,
                          local_to_external_ship_identities=comparisons)
    save(HERE/(date+".json"), dict(date=date,coasts=out,roster=roster,history_used=False))
    print(date,roster,thresholds,flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("calibration","target"))
    evaluate(cli.parse_args().stage)
