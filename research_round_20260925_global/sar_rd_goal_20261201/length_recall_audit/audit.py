"""Reconcile recall and its sensitivity to missing AIS lengths on two public development passes."""
import argparse
import csv
import importlib.util
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SAR_RD_PUBLIC_RESEARCH_ROOT", HERE.parent))
EXPERIMENT = ROOT / "multidate_dense_control"
REPLAY = ROOT / "dense_later_replay"
sys.path.insert(0, str(REPLAY))
spec = importlib.util.spec_from_file_location("historical_replay_score", REPLAY / "score.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
from evaluate import xyz as call_positions
from build_source_event_map import collapse
from score_ground import xyz as reference_position

DAYS = ("20200824", "20200910")
MODELS = ("position_double_equal", "random_double_equal")
BINS = ("under_50", "50_to_under_100", "100_and_up", "unknown")


def read(path):
    return json.loads(path.read_bytes())


def length_group(rows):
    numeric = set()
    for row in rows:
        value = row["vessel_length_m"].strip()
        if value:
            number = float(value)
            if math.isfinite(number) and number > 0:
                numeric.add(number)
    if len(numeric) > 1:
        raise ValueError("Inconsistent lengths within a single event")
    if not numeric:
        return "unknown"
    length, = numeric
    return BINS[0] if length < 50 else BINS[1] if length < 100 else BINS[2]


def metadata(day):
    folder, feature, *_ = replay.common(day)
    product = feature["properties"]["product"]
    grouped = defaultdict(list)
    with (folder / "source.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["SLC_product_identifier"] == product:
                grouped[row["detect_id"]].append(row)
    result = {}
    for rows in grouped.values():
        record, _ = collapse(rows)
        if record["is_vessel"] is not True or record["confidence"] not in ("HIGH", "MEDIUM"):
            continue
        point = tuple(reference_position(float(rows[0]["detect_lat"]), float(rows[0]["detect_lon"])))
        if point in result:
            raise ValueError("Distinct ship events have identical positions")
        result[point] = (length_group(rows), record["confidence"], record["source"] or "UNKNOWN")
    return result


def match(calls, refs, cut):
    """Independently reproduce the event mask and ledger for one (already suppressed) mosaic."""
    coords = np.stack([point for _, point in refs])
    tree = cKDTree(coords)
    hit = set()
    ledger = Counter()
    for score, point, _ in calls:
        if score < cut:
            break
        near = sorted(tree.query_ball_point(point, 200), key=lambda j: np.linalg.norm(coords[j] - point))
        ship = [j for j in near if refs[j][0] == "ship"]
        found = next((j for j in ship if j not in hit), None)
        if found is not None:
            hit.add(found)
            kind = "tp"
        elif ship:
            kind = "duplicate"
        elif any(refs[j][0] == "uncertain" for j in near):
            kind = "ignored"
        else:
            kind = "explicit_nonship" if near else "unmatched"
        ledger[kind] += 1
    return ledger, hit


def summarize(records):
    out = {}
    for group in BINS + ("all",):
        rows = [(a, b) for label, a, b in records if group == "all" or label == group]
        n = len(rows)
        m = Counter(rows)
        out[group] = {
            "events": n, "both": m[True, True], "focused_initialization_only": m[True, False],
            "random_initialization_only": m[False, True], "neither": m[False, False],
            "focused_initialization_hits": sum(a for a, _ in rows),
            "random_initialization_hits": sum(b for _, b in rows),
        }
        for k in ("focused_initialization", "random_initialization"):
            hits = out[group][k + "_hits"]
            out[group][k + "_misses"] = n - hits
            out[group][k + "_recall"] = hits / n if n else None
    # Sharp marginal bounds for each size class if missing lengths can be anywhere.
    u = out["unknown"]
    for g in BINS[:-1]:
        n = out[g]["events"]
        for k in ("focused_initialization", "random_initialization"):
            h, uh, um = out[g][k + "_hits"], u[k + "_hits"], u[k + "_misses"]
            if n:
                limits = [h / (n + um), (h + uh) / (n + uh)]
            elif uh or um:
                limits = [0. if um else 1., 1. if uh else 0.]
            else:
                limits = None
            out[g][k + "_bounds_with_unknown_lengths_given_nonempty_class"] = limits
    return out


def run(data):
    replay.scan.geolibs()
    locks = read(EXPERIMENT / "thresholds_equal.json")["locks"]
    prior = read(EXPERIMENT / "pooled_equal.json")["full_supported"]["models"]
    levels = list(locks[MODELS[0]]) + ["posthoc_same_80"]
    thresholds = {k: dict(locks[k], posthoc_same_80=prior[k]["ranking"]["first_group_at_recall80"]["threshold"]) for k in MODELS}
    result = {}
    pooled = defaultdict(list)
    ledgers = defaultdict(Counter)
    for day in DAYS:
        original, refs, aff, inverse, grid = replay.get_refs(day, data / REPLAY.name / day)
        attributes = metadata(day)
        detailed = read(EXPERIMENT / f"scores_equal_{day}.json")["models"]
        groups = {j: attributes[tuple(pos)] for j, (role, pos) in enumerate(refs) if role == "ship"}
        coverage = {}
        for label, ref in (("nominal", original), ("supported", refs)):
            table = Counter(attributes[tuple(pos)] for role, pos in ref if role == "ship")
            coverage[label] = [dict(length_group=g, confidence=c, source=s, count=n) for (g, c, s), n in sorted(table.items())]
        by_level = {}
        with np.load(data / EXPERIMENT.name / (day + "_equal.npz"), allow_pickle=False) as cache:
            inputs = {k: call_positions(cache[k], inverse, aff) for k in MODELS}
        for mode in levels:
            hits = {}
            counts = {}
            for k in MODELS:
                cut = thresholds[k][mode]
                if cut is None:
                    counts[k] = None
                    continue
                ledger, hits[k] = match(inputs[k], refs, cut)
                if mode != "posthoc_same_80":
                    assert ledger == Counter(detailed[k]["full_supported"]["locked"][mode]["breakdown"])
                ledgers[mode, k].update(ledger)
                counts[k] = dict(ledger)
            if len(hits) == len(MODELS):
                rows = [(att[0], j in hits[MODELS[0]], j in hits[MODELS[1]]) for j, att in groups.items()]
                pooled[mode].extend(rows)
                summary = summarize(rows)
                assert summary["all"]["events"] == len(groups)
            else:
                summary = None
            by_level[mode] = dict(counts=counts, by_length=summary)
        result[day] = dict(area_km2=grid["area_km2"], reference_counts=coverage, workpoints=by_level)
    combined = {}
    for mode in levels:
        counts = {}
        for k in MODELS:
            entry = prior[k]["ranking"]["first_group_at_recall80"] if mode == "posthoc_same_80" else prior[k]["locked"][mode]
            if entry is None:
                assert thresholds[k][mode] is None
                counts[k] = None
            else:
                assert ledgers[mode, k] == Counter(entry["breakdown"])
                counts[k] = {f: entry[f] for f in ("tp", "fp", "fn", "precision", "recall", "fp_per_1000_km2", "breakdown")}
        combined[mode] = dict(counts=counts, by_length=summarize(pooled[mode]) if mode in pooled else None)
    out = dict(development_only=True, dates=result, pooled=combined, locked_and_diagnostic_thresholds=thresholds)
    (HERE / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    run(parser.parse_args().data)
