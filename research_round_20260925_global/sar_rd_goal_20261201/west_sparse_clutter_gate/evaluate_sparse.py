"""Recalibrate selective rejection on the existing measured coherence support."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_coherence_decay"))
sys.path.insert(0, str(HERE))
import evaluate_curve as curve
from strip_reads import sample

PROBABILITIES = (.50, .65, .75, .85, .90, .95)
EMPTY = ("none", 1.01)
RULES = (EMPTY,) + tuple((action, q) for action in ("soft", "hard") for q in PROBABILITIES)
PRIORITIES = ("benchmark_extras", "explicit_nonship")


def select_edit(record, score, keep, p, rule):
    """All three policies start from the identical long-interval baseline."""
    new = score.copy()
    accept = keep.copy()
    accept[record["offsets"][record["veto"]["long_time_gate"]]] = False
    action, q = rule
    at = record["offsets"]
    chosen = record["ready"] & accept[at] & (p >= q)
    touched = at[chosen]
    if action == "hard":
        accept[touched] = False
    if action == "soft":
        new[touched, 0] -= .5 * p[chosen]
    return new[accept & (new[:, 0] >= curve.CUT)], int(len(touched))


def replay(frames, family, rule, ships, area):
    daily, edits = {}, {}
    for day, (record, score, graph, keep, p) in frames.items():
        selected, edits[day] = select_edit(record, score, keep, p[family], rule)
        daily[day] = graph.mark(selected)
    engine = curve.engine
    report = engine.earlier_score.snapshot(engine.rank_inputs(daily), curve.CUT, ships, area)
    return {"rule": list(rule), "changed": edits, "result": report}


def lock_rules(early, training, measurement):
    n, area = curve.engine.EXPECTED_TRAIN_AND_LOCK
    baseline = replay(early, curve.MODELS[0], EMPTY, n, area)["result"]
    assert (baseline["tp"], baseline["fp"]) == (71, 213), baseline
    target = {day: stats.get("tp", 0) for day, stats in baseline["days"].items()}
    arms, selected = {}, {}
    for family in curve.MODELS:
        arms[family] = [replay(early, family, r, n, area) for r in RULES]
        good = [p for p in arms[family] if preserves(p, target)]
        selected[family] = {policy: choose(good, policy)["rule"] for policy in PRIORITIES}
    return {"classifier": training, "measurement": measurement, "baseline": baseline,
            "minimum_hits_by_day": target, "july_grid": arms, "selected": selected,
            "late_objects_not_read_during_calibration": True, "formal_confirmation_scored": False}


def preserves(point, target):
    return all(point["result"]["days"].get(d, {}).get("tp", 0) >= v for d, v in target.items())


def choose(points, priority):
    def key(point):
        s = point["result"]
        extra, known = s["fp"], s["breakdown"].get("explicit_nonship", 0)
        metrics = (extra, known) if priority == PRIORITIES[0] else (known, extra)
        action, q = point["rule"]
        return (*metrics, sum(point["changed"].values()), -q, ("none", "soft", "hard").index(action))
    return min(points, key=key)


def late_reports(frames, locks, n, area):
    baseline = replay(frames, curve.MODELS[0], EMPTY, n, area)
    selected, comparison = {}, {}
    for arm, options in locks["selected"].items():
        selected[arm] = {k: replay(frames, arm, r, n, area) for k, r in options.items()}
        comparison[arm] = {k: replay(frames, arm, r, n, area)
                           for k, r in (("hard_085", ("hard", .85)), ("dense_soft", ("soft", 0.)))}
    return {"baseline": baseline, "locked": selected, "registered_diagnostics": comparison,
            "extra_budget": int(area // 1000)}


def observed_bank(data, project):
    wind, engine = curve.wind, curve.engine
    groups = [(d, s) for d in wind.EARLY for s in ("train", "full")]
    groups.extend((d, s) for d in wind.LATE for s in engine.SCOPES)
    bank = {g: curve.rows_for(data, project, *g) for g in groups}
    geos = {g: (r["xy"], r["zone"]) for g, r in bank.items()}
    profiles, intensities, receipt = sample(geos, curve)
    for g, record in bank.items():
        curve.attach(record, profiles[g], intensities[g])
    return bank, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    wind, engine = curve.wind, curve.engine
    bank, receipt = observed_bank(args.data, args.project)
    print("Public measurements read; fitting July heads", flush=True)
    inputs = {d: bank[d, "train"] for d in wind.EARLY}
    model, training = curve.fit(inputs)
    model2, training2 = curve.fit(inputs)
    prior = engine.audit.read(curve.HERE / "lock.json")
    assert training == training2 == prior["classifier"]
    wind_rows, _ = wind.archive_weather(args.project / "engineering_local/train_labels.tar.zst")
    wind_heads, wind_training = wind.fit(args.project, args.data, wind_rows)
    wind_lock = engine.audit.read(wind.HERE / "lock.json")
    assert wind_training == wind_lock["training"]
    width = wind_lock["calibrated"]["catalogue_real_weather"]["selected"]["width"]

    def frames(days, scope, heads):
        return curve.stage(args.data, args.project, days, scope, bank, heads, wind_rows, wind_heads, width)

    lock = lock_rules(frames(wind.EARLY, "full", model), training, receipt)
    assert lock == lock_rules(frames(wind.EARLY, "full", model2), training2, receipt)
    engine.save(HERE / "lock.json", lock)
    print("July selectors written before late matching:", lock["selected"], flush=True)
    results = {}
    for scope, (area, ships) in engine.SCOPES.items():
        a = late_reports(frames(wind.LATE, scope, model), lock, ships, area)
        b = late_reports(frames(wind.LATE, scope, model2), lock, ships, area)
        assert a == b
        expected = (135, 349) if scope == "full" else (27, 49)
        assert (a["baseline"]["result"]["tp"], a["baseline"]["result"]["fp"]) == expected
        results[scope] = a
    engine.save(HERE / "results.json", {"scopes": results, "formal_confirmation_scored": False,
                                      "same_measurement_refit_and_rematch_equal": True})


if __name__ == "__main__":
    main()
