"""Compare two saved detection lists on the two held-out development acquisitions."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist
from shapely.geometry import Point, shape
from shapely.prepared import prep

from build_source_event_map import collapse
from score_ground import geocode, mark_scene, xyz


MODELS = ("projected", "focused")
OUTCOMES = ("both", "projected_only", "focused_only", "neither")
GROUPS = {
    "source": ("ais/manual", "ais", "manual", "detector"),
    "confidence": ("HIGH", "MEDIUM"),
    "shore": ("within_2_km", "beyond_2_km", "unknown"),
    "length_m": ("under_25", "25_to_under_50", "50_to_under_100", "100_or_more", "unknown"),
}


def length_group(rows):
    values = {float(r["vessel_length_m"]) for r in rows if r["vessel_length_m"].strip()}
    if not values:
        return "unknown"
    if len(values) != 1:
        raise ValueError("Swath rows disagree on vessel length")
    length = values.pop()
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Invalid reported vessel length")
    return GROUPS["length_m"][np.searchsorted([25, 50, 100], length, side="right")]


def reference(source, regions):
    grouped = defaultdict(lambda: defaultdict(list))
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            scene = row["SLC_product_identifier"]
            if scene in regions:
                grouped[scene][row["detect_id"]].append(row)
    all_events = {}
    for scene, region in regions.items():
        events = []
        for rows in grouped[scene].values():
            positions = {(float(r["detect_lat"]), float(r["detect_lon"])) for r in rows}
            if len(positions) != 1:
                raise ValueError("Swath rows disagree on location")
            lat, lon = positions.pop()
            if not region.covers(Point(lon, lat)):
                continue
            event, _ = collapse(rows)
            confidence = event["confidence"]
            role = "uncertain"
            if confidence in GROUPS["confidence"] and event["is_vessel"] is not None:
                role = "ship" if event["is_vessel"] else "nonship"
            km = event["xView3_shoreline_distance_from_shore_km"]
            shore = "unknown" if km is None else "within_2_km" if km <= 2 else "beyond_2_km"
            events.append(dict(pos=xyz(lat, lon), role=role, confidence=confidence,
                               source=event["source"] or "unknown", shore=shore, length_m=length_group(rows)))
        all_events[scene] = events
    return all_events


def outcomes(flags):
    return OUTCOMES[0 if all(flags) else 1 if flags[0] else 2 if flags[1] else 3]


def diagnose(events, calls):
    ordered = sorted(calls, key=lambda c: -c[0])
    centers = np.asarray([p for _, p, _ in ordered]).reshape(-1, 3)
    truth_pos = np.asarray([e["pos"] for e in events]).reshape(-1, 3)
    distances = cdist(centers, truth_pos)
    ship = np.asarray([e["role"] == "ship" for e in events])
    unsure = np.asarray([e["role"] == "uncertain" for e in events])
    nonship = np.asarray([e["role"] == "nonship" for e in events])
    retained, merged, used = [], set(), set()
    alarms_at_nonships = Counter()
    for k, (_, pos, patch) in enumerate(ordered):
        if k in merged:
            continue
        retained.append(k)
        neighbors = np.flatnonzero(np.linalg.norm(centers[k+1:] - pos, axis=1) <= 75) + k + 1
        merged.update(j for j in neighbors if ordered[j][2] != patch)
        near = distances[k] <= 200
        free_ships = [j for j in np.flatnonzero(near & ship) if j not in used]
        if free_ships:
            used.add(min(free_ships, key=distances[k].__getitem__))
        elif not np.any(near & (ship | unsure)) and np.any(near & nonship):
            ids = np.flatnonzero(near & nonship)
            nearest = ids[np.argmin(distances[k, ids])]
            alarms_at_nonships[events[nearest]["shore"]] += 1
    marks, official_merges = mark_scene([(e["role"], e["pos"]) for e in events], calls)
    score_counts = Counter(kind for _, kind in marks)
    if (len(used) != score_counts["tp"] or sum(alarms_at_nonships.values()) != score_counts["explicit_nonship"]
            or len(merged) != official_merges):
        raise ValueError("Association differs from the primary 200 m scorer")
    nearest = np.min(distances[retained], axis=0) if retained else np.full(len(events), np.inf)
    return used, nearest, dict(retained_calls=len(retained), benchmark_categories=dict(score_counts),
                               alarms_at_explicit_nonship_by_reference_shore=dict(alarms_at_nonships))


def tally(rows):
    out = {"ships": len(rows)}
    for field in ("paired_200m", "nearest_within_200m", "nearest_within_500m"):
        counts = Counter(r[field] for r in rows)
        out[field] = {v: counts[v] for v in OUTCOMES}
    return out


def grouped_summary(rows):
    by = {}
    for attr, bins in GROUPS.items():
        by[attr] = {val: tally([r for r in rows if r[attr] == val])
                    for val in sorted(set(bins) | {r[attr] for r in rows})}
    return dict(all=tally(rows), by=by,
                shore_confidence={s: {c: tally([r for r in rows if r["shore"] == s and r["confidence"] == c])
                                       for c in GROUPS["confidence"]} for s in GROUPS["shore"]})


def run(args):
    features = json.loads(args.water.read_text())["features"]
    regions = {f["properties"]["product"]: prep(shape(f["geometry"])) for f in features}
    areas = {f["properties"]["product"]: f["properties"]["area_km2"] for f in features}
    patches = json.loads(args.footprints.read_text())["features"]
    pieces = {str(f["properties"]["id"]): prep(shape(f["geometry"])) for f in patches}
    if len(regions) != 2 or len(pieces) != 311 or abs(sum(areas.values()) - 2636.192) > .001:
        raise ValueError("Expected both validation acquisitions in the common Natural Earth sea area")
    references = reference(args.source, regions)
    predictions = {}
    for model in MODELS:
        config = SimpleNamespace(predictions=getattr(args, model), format=model, validation=args.validation, safe=args.safe)
        predictions[model] = geocode(config, regions, pieces)
    overall, by_scene = [], {}
    for scene, events in references.items():
        results = {m: diagnose(events, predictions[m][scene]) for m in MODELS}
        rows = []
        for i, event in enumerate(events):
            if event["role"] != "ship":
                continue
            row = {k: event[k] for k in GROUPS}
            row["paired_200m"] = outcomes([i in results[m][0] for m in MODELS])
            for radius in (200, 500):
                row[f"nearest_within_{radius}m"] = outcomes([results[m][1][i] <= radius for m in MODELS])
            rows.append(row)
        by_scene[scene] = dict(area_km2=areas[scene], calls={m: results[m][2] for m in MODELS}, **grouped_summary(rows))
        overall.extend(rows)
    if len(overall) != 87:
        raise ValueError("The search mask did not return 87 eligible validation ships")
    joint_misses = [r for r in overall if r["paired_200m"] == "neither"]
    result = dict(split="development_validation", mask="Natural Earth", area_km2=sum(areas.values()),
                  prediction_policy="all stored eligible calls; unchanged score floor; 75 m cross-patch suppression",
                  primary_radius_m=200, diagnostic_radius_m=500, shore_field="xView3_shoreline_distance_from_shore_km",
                  near_shore_max_km=2, overall=grouped_summary(overall), both_missed_at_200m=grouped_summary(joint_misses),
                  acquisitions=by_scene)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("source", "validation", "safe", "water", "footprints", "projected", "focused", "out"):
        cli.add_argument("--" + argument, required=True, type=Path)
    run(cli.parse_args())
