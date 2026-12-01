"""Compare aggregate error composition, shared reference ships and collateral loss after inference."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import shape
from shapely.prepared import prep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from score_ground import geocode, mark_scene, metrics, reference_by_product


def read(path):
    return json.loads(path.read_text())


def trace_ships(events, calls, cutoff):
    """Trace identities using the evaluator's stable order, association and cross-chip suppression."""
    calls = sorted((r for r in calls if r[0] >= cutoff), key=lambda r: -r[0])
    refs = cKDTree(np.array([r[1] for r in events]).reshape(-1, 3))
    alerts = cKDTree(np.array([r[1] for r in calls]).reshape(-1, 3))
    hit, merged = set(), set()
    for idx, (_, position, patch) in enumerate(calls):
        if idx in merged:
            continue
        merged.update(other for other in alerts.query_ball_point(position, 75)
                      if other > idx and calls[other][2] != patch)
        near = sorted(refs.query_ball_point(position, 200), key=lambda j: np.linalg.norm(events[j][1] - position))
        new = next((j for j in near if events[j][0] == "ship" and j not in hit), None)
        if new is not None:
            hit.add(new)
    marks, _ = mark_scene(events, calls)
    if len(hit) != sum(kind == "tp" for _, kind in marks):
        raise ValueError("Count disagrees with standard evaluator")
    return hit, marks


def matched(truth, calls, threshold, area):
    identities, counters = set(), Counter()
    for scene in truth:
        hits, marks = trace_ships(truth[scene], calls[scene], threshold)
        identities.update((scene, j) for j in hits)
        counters.update(kind for _, kind in marks)
    ships = sum(kind == "ship" for events in truth.values() for kind, _ in events)
    return metrics(counters, ships, area, threshold), identities


def agreement(before, after):
    return dict(shared_ship_events=len(before & after), lost_ship_events=len(before - after),
                new_ship_events=len(after - before))


def audit(args):
    study = args.study
    work = study / "explicit_nonship_training"
    geo = study / "engineering_local"
    footprints = read(geo / "val_searchable.geojson")["features"]
    chips = {str(f["properties"]["id"]): prep(shape(f["geometry"])) for f in footprints}
    if len(chips) != 311:
        raise ValueError("Need the complete validation acquisition partition")
    paths = {"binary": study / "focused_adapt/private/phase_predictions.json",
             "three": work / "private/ship.json",
             "historical": study / "polarimetric_rerank/private/filtered_1.json"}
    cond = read(work / "private/conditional.json")
    historical = read(paths["historical"])
    lookup = {}
    for k, row in historical.items():
        full = {tuple(box): s for box, s in zip(cond[k]["boxes"], cond[k]["scores"])}
        if len(full) != len(cond[k]["boxes"]):
            raise ValueError("Cannot uniquely associate identical full boxes")
        for box, score in zip(row["boxes"], row["scores"]):
            key = (k, score)
            if key in lookup:
                raise ValueError("Repeated within-chart historical score")
            lookup[key] = full[tuple(box)]
    results = {}
    for mask, watername, basename in (("ne", "val_searchable_water", "ground_phase_val"),
                                     ("gshhg", "val_water_gshhg_full", "ground_phase_sensitivity")):
        water = read(geo / (watername + ".geojson"))["features"]
        area = sum(w["properties"]["area_km2"] for w in water)
        regions = {f["properties"]["product"]: prep(shape(f["geometry"])) for f in water}
        truth = reference_by_product(geo / "SLCvalidation.csv", regions)
        calls = {mode: geocode(SimpleNamespace(predictions=p, format="projected", validation=study / "weak_ranking/val_private",
                                               safe=geo / "safe_annotations"), regions, chips)
                 for mode, p in paths.items()}
        before = read(study / "focused_adapt" / (basename + ".json"))["first80"]
        primary = read(work / ("ground_ship_" + mask + ".json"))["first80"]
        old, old_hits = matched(truth, calls["binary"], before["threshold"], area)
        new, new_hits = matched(truth, calls["three"], primary["threshold"], area)
        if old != before or new != primary:
            raise ValueError("Trace does not reproduce the prior evaluation")
        applied, at_old = matched(truth, calls["three"], before["threshold"], area)
        point = read(study / "polarimetric_rerank" / ("ground_physics_history_" + mask + ".json"))["first80"]
        cohorts, rejected = Counter(), Counter()
        for scene, rows in calls["historical"].items():
            selected = [x for x in rows if x[0] >= point["threshold"]]
            key_by_score = {s: k for s, _, k in selected}
            if len(key_by_score) != len(selected):
                raise ValueError("Historical score must identify a unique candidate within each acquisition")
            marks, _ = mark_scene(truth[scene], selected)
            for score, kind in marks:
                cohorts[kind] += 1
                if lookup[(key_by_score[score], score)] < .5:
                    rejected[kind] += 1
        if dict(cohorts) != point["breakdown"]:
            raise ValueError("Incorrect historical cohort")
        results[mask] = {
            "first80_identity_change": agreement(old_hits, new_hits),
            "new_at_binary_first80_threshold": applied,
            "old_threshold_identity_change": agreement(old_hits, at_old),
            "historical_image_only_rejection_audit": {
                "previous_threshold": point["threshold"], "cohort": cohorts, "rejected": rejected,
                "definition": "strictly greater nonship logit than ship logit on same fixed image box"
            }
        }
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    audit(parser.parse_args())
