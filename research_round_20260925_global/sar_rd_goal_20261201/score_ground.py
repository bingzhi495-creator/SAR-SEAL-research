"""Score a blind validation scan against all upstream events inside a common searchable sea area."""
import argparse
from collections import Counter, defaultdict
import csv
import itertools
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Point, shape
from shapely.prepared import prep

from build_source_event_map import collapse
from rc_geolocation import ChipGeometry


def xyz(lat, lon):
    a, b = np.deg2rad([lat, lon])
    return 6371008.8 * np.array([np.cos(a)*np.cos(b), np.cos(a)*np.sin(b), np.sin(a)])


def reference_by_product(csv_path, regions):
    grouped = defaultdict(lambda: defaultdict(list))
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            scene = row["SLC_product_identifier"]
            if scene in regions:
                grouped[scene][row["detect_id"]].append(row)
    truth = {}
    for scene, region in regions.items():
        events = []
        for rows in grouped[scene].values():
            pts = {(float(r["detect_lat"]), float(r["detect_lon"])) for r in rows}
            if len(pts) != 1:
                raise ValueError("Inconsistent source position within a detection")
            lat, lon = pts.pop()
            if not region.covers(Point(lon, lat)):
                continue
            obj, _ = collapse(rows)
            role = "uncertain"
            if obj["confidence"] in ("HIGH", "MEDIUM") and obj["is_vessel"] is not None:
                role = "ship" if obj["is_vessel"] else "nonship"
            events.append((role, xyz(lat, lon)))
        truth[scene] = events
    return truth


def read_predictions(args):
    raw = json.loads(args.predictions.read_text(encoding="utf-8"))
    if args.format == "chart":
        return {str(r["patch"]): r["calls"] for r in raw}
    if args.format == "blind":
        return {r["id"]: r["predictions"][args.model] for r in raw}
    if args.format == "publisher":
        return {k: v["points"] for k, v in raw.items()}
    centers = {}
    for key, item in raw.items():
        if len(item["scores"]) != len(item["boxes"]):
            raise ValueError("Prediction boxes and scores differ in size for chart " + key)
        centers[key] = [[s, (b[1]+b[3])/2, (b[0]+b[2])/2] for s,b in zip(item["scores"],item["boxes"])]
    return centers


def geocode(args, regions, pieces, expected_charts=311):
    scores = read_predictions(args)
    if set(scores) != set(pieces) or len(scores) != expected_charts:
        raise ValueError("Predictions must cover every registered chart")
    geos = defaultdict(list)
    charts = sorted(args.validation.glob("*-vh-*-VD_*_rescaled.npy"))
    ids = [re.search(r"VD_(\d+)_rescaled", path.name)[1] for path in charts]
    if len(ids) != len(pieces) or set(ids) != set(pieces):
        raise ValueError("Signal coverage differs from the registered validation chart set")
    for path, idx in zip(charts,ids):
        patch = ET.parse(args.validation / ("DB_OPENSAR_VD_" + idx + ".xml")).getroot()
        scene = patch.findtext("SARData/SARProduct")
        rc = np.load(path, allow_pickle=False, mmap_mode="r")
        geom = ChipGeometry.from_metadata(patch, args.safe, rc.shape)
        records = np.asarray(scores[idx], dtype=float).reshape(-1, 3)
        if not len(records):
            continue
        rank, t, x = records.T
        if not np.isfinite(records).all():
            raise ValueError("Nonfinite detector output")
        if args.format in ("focused", "projected"):
            y = t
        else:
            ok = geom.valid(t, x)
            rank, t, x = rank[ok], t[ok], x[ok]
            y, x = geom.focused(t, x)
        la, lo = geom.geo(y, x)
        for score, lat, lon in zip(rank, la, lo):
            point = Point(lon, lat)
            if pieces[idx].covers(point) and regions[scene].covers(point):
                geos[scene].append((float(score), xyz(lat, lon), idx))
    return geos


def mark_scene(events, calls):
    marks = []
    calls = sorted(calls, key=lambda row: -row[0])
    ref_tree = cKDTree(np.array([o[1] for o in events]).reshape(-1, 3))
    call_tree = cKDTree(np.array([o[1] for o in calls]).reshape(-1, 3))
    used, merged = set(), set()
    for j, (score, pos, patch) in enumerate(calls):
        if j in merged:
            continue
        for other in call_tree.query_ball_point(pos, 75):
            if other > j and patch != calls[other][2]:
                merged.add(other)
        nearby = sorted(ref_tree.query_ball_point(pos, 200), key=lambda k: np.linalg.norm(pos-events[k][1]))
        hit = next((k for k in nearby if k not in used and events[k][0] == "ship"), None)
        if hit is not None:
            used.add(hit)
            kind = "tp"
        elif any(events[k][0] == "ship" for k in nearby):
            kind = "duplicate"
        elif any(events[k][0] == "uncertain" for k in nearby):
            kind = "ignored"
        elif any(events[k][0] == "nonship" for k in nearby):
            kind = "explicit_nonship"
        else:
            kind = "unmatched"
        marks.append((score, kind))
    return marks, len(merged)


def metrics(counts, ships, area, score):
    tp = counts["tp"]
    fp = counts["duplicate"] + counts["explicit_nonship"] + counts["unmatched"]
    return dict(threshold=score, tp=tp, fp=fp, fn=ships-tp, precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/ships if ships else None, fp_per_1000_km2=1000*fp/area,
                breakdown=dict(counts))


def curve(marks, ships, area):
    counts = Counter()
    points = []
    for score, group in itertools.groupby(sorted(marks, key=lambda r: -r[0]), key=lambda r: r[0]):
        counts.update(kind for _, kind in group)
        points.append(metrics(counts, ships, area, score))
    return points


def main(a):
    features = json.loads(a.water.read_text(encoding="utf-8"))["features"]
    regions = {v["properties"]["product"]: prep(shape(v["geometry"])) for v in features}
    areas = {v["properties"]["product"]: v["properties"]["area_km2"] for v in features}
    chips = json.loads(a.footprints.read_text(encoding="utf-8"))["features"]
    pieces = {str(v["properties"]["id"]): prep(shape(v["geometry"])) for v in chips}
    if len(regions) != 2 or len(pieces) != 311:
        raise ValueError("Validation footprint mismatch")
    truth = reference_by_product(a.source, regions)
    detections = geocode(a, regions, pieces)
    refs = {s: Counter(v[0] for v in events) for s, events in truth.items()}
    marked, scopes = {}, {}
    for scene in regions:
        marked[scene], merged = mark_scene(truth[scene], detections[scene])
        scopes[scene] = dict(truth=dict(refs[scene]), area_km2=areas[scene], merges=merged)
    marks = list(itertools.chain.from_iterable(marked.values()))
    series = curve(marks, sum(v["ship"] for v in refs.values()), sum(areas.values()))
    if a.curve_out:
        # For an allowed count of benchmark false alarms, return the highest recall.
        # Equal-score groups are indivisible. Threshold ties retain the higher cutoff.
        caps = [0,1,2,5,10,20,50,100,200,500,1000,2000,5000,10000]
        budget_curve = {}
        for cap in caps:
            allowed = [p for p in series if p["fp"] <= cap]
            budget_curve[cap] = max(allowed, key=lambda p:(p["tp"],p["threshold"])) if allowed else None
        a.curve_out.write_text(json.dumps(dict(model=a.model, area_km2=sum(areas.values()),
                               n_ship=sum(v["ship"] for v in refs.values()), by_fp_cap=budget_curve),
                               indent=2)+"\n", encoding="utf-8")
    feasible = [p for p in series if p["precision"] is not None and p["precision"] >= .9 and p["fp_per_1000_km2"] <= 1]
    best = max(feasible, key=lambda p: (p["recall"], p["threshold"])) if feasible else None
    first80 = next((p for p in series if p["recall"] >= .8), None)
    for scene in scopes:
        for name, point in (("best_budget", best), ("first80", first80)):
            if point is not None:
                threshold = point["threshold"]
                counts = Counter(kind for score, kind in marked[scene] if score >= threshold)
                scopes[scene][name] = metrics(counts, refs[scene]["ship"], areas[scene], threshold)
    out = dict(split="validation", model=a.model, input=a.format, exposure=a.water.name,
               association_m=200, cross_patch_dedup_m=75, area_km2=sum(areas.values()),
               acquisitions=scopes, reference_roles=dict(sum(refs.values(), Counter())),
               best_budget=best, first80=first80, lowest_emitted_threshold=series[-1] if series else None,
               benchmark_pass=bool(best and best["recall"] >= .8),
               independent_test_status="unscored", operational_false_alert_density=None)
    a.out.write_text(json.dumps(out, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("model", "area_km2", "reference_roles", "best_budget", "first80", "benchmark_pass")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("validation", "safe", "source", "predictions", "water", "footprints", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--format", choices=["chart", "blind", "publisher", "focused", "projected"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--curve-out", type=Path)
    main(p.parse_args())
