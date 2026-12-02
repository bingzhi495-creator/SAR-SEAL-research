"""Freeze RD-only operating points and evaluate on two later development acquisitions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from student import ARMS, EARLY, PUBLIC, audit, fit, predict, read_rd, sphere
from teacher import read_teacher
from inputs import references
from study import EXPECTED_TRAIN_AND_LOCK, RAW, SCOPES, STRICT, earlier_score, original, save, scene_for
from study import track_alerts, turnover
sys.path.insert(0, str(PUBLIC))
from focused_teacher_hard_pairs.study import exclusive, group_pairs, ranking

METHODS = ("original", *ARMS)
MODES = ("cal_strict", "cal_recall80")


def threshold(point):
    return None if point is None else point["threshold"]


def points(marked, n, area, *, conservative):
    cut = earlier_score.summarize(marked, n, area, conservative=conservative)
    return {m: earlier_score.snapshot(marked, cut[m], n, area, conservative=conservative) for m in MODES}


def calibrate(data, project, output, beginning=None):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    model, trained = fit(data, project) if beginning is None else beginning
    n, area = EXPECTED_TRAIN_AND_LOCK
    marked = {name: {} for name in METHODS}
    counts = {}
    for day in EARLY:
        candidates = predict(model, *read_rd(data, day, "full"))
        events, grid = references(project, data, day)
        counts[day] = dict(Counter(role for role, _ in events))
        xyz = sphere(candidates["original"], grid)
        for name, calls in candidates.items():
            rows, merged = mark_scene(events, [(float(s), position, 0) for s, position in zip(calls[:, 0], xyz, strict=True)])
            assert len(rows) == len(calls) and merged == 0
            marked[name][day] = rows
    assert sum(v["ship"] for v in counts.values()) == n
    report = {k: points(v, n, area, conservative=False) for k, v in marked.items()}
    conservative = {k: points(v, n, area, conservative=True) for k, v in marked.items()}
    baseline = audit.read(PUBLIC / "dense_polar_channels/calibration.json")["aligned"]["locked"]
    for mode in MODES:
        for key in ("threshold", "breakdown"):
            assert report["original"][mode][key] == baseline[mode][key]
    save(output, dict(training=trained, threshold_source="early isolated calibration blocks",
                      scopes=counts, n=n, area_km2=area, by_method=report, conservative=conservative,
                      late_reference_read_before_freeze=False, inference_modality="RD only",
                      official_confirmation_scored=False, baseline_workpoints_exact=True))


def matched_identity(data, day, scope, predictions, truth, origin):
    # Diagnostic alone opens the GEC mosaic cache. Every detection score already exists.
    calls = predictions["original"]
    rows, ship = exclusive(calls, truth, origin)
    support, _, focus = read_teacher(data, day, calls, scope, audit.ordinary)
    direct = np.full(len(calls), np.nan)
    direct[support] = focus
    fields = {k: matrix[rows, 0] for k, matrix in predictions.items()}
    fields["observed_focus_contrast"] = direct[rows]
    results = {}
    for name, keep in (("all", np.ones(len(rows), bool)), ("common_observed_focus", support[rows])):
        pos, neg = group_pairs(calls[rows, 0], ship, keep, .15)
        results[name] = dict(pairs=len(pos), eligible_ship=int((keep & ship).sum()),
                             eligible_nonship=int((keep & ~ship).sum()))
        branches = fields if name == "common_observed_focus" else {k: fields[k] for k in METHODS}
        results[name]["ordering"] = {k: ranking(v, pos, neg) for k, v in branches.items()}
    return results


def run_replay(data, project, lock_path, output, beginning=None):
    existing = audit.ordinary(lock_path).read_bytes()
    lock = json.loads(existing)
    assert not lock["late_reference_read_before_freeze"] and lock["baseline_workpoints_exact"]
    model, training = fit(data, project) if beginning is None else beginning
    assert lock["training"] == training
    result = {}
    day_origins = {day: audit.origin(data, day, original(data, day, "full")) for day in audit.DAYS}
    late_truth = {day: audit.references(project, data, day, origin) for day, origin in day_origins.items()}
    archived = audit.read(PUBLIC / "west_native_window_transfer/results.json")
    for scope, (area, ships) in SCOPES.items():
        marked = {name: {} for name in METHODS}
        scenes, diagnostics = {}, {}
        for day in audit.DAYS:
            calls, design = read_rd(data, day, scope)
            predictions = predict(model, calls, design)
            origin, truth = day_origins[day], late_truth[day][scope]
            scenes[day] = scene_for(calls, truth, origin)
            for key, a in predictions.items():
                marked[key][day] = scenes[day].mark(a)
            diagnostics[day] = matched_identity(data, day, scope, predictions, truth, origin)
        assert sum(len(s.ship_ids) for s in scenes.values()) == ships
        _, original_hits = track_alerts(marked["original"], scenes, RAW)
        methods, hits_by_arm = {}, {}
        for arm, rows in marked.items():
            obs = {day: [r[:2] for r in values] for day, values in rows.items()}
            lock_m = lock["by_method"][arm]
            conservative_m = lock["conservative"][arm]
            ahead = {m: earlier_score.snapshot(obs, threshold(lock_m[m]), ships, area) for m in MODES}
            original_cut = {k: earlier_score.snapshot(obs, t, ships, area)
                            for k, t in (("original_high_recall", RAW), ("original_strict", STRICT))}
            conservative = {m: earlier_score.snapshot(obs, threshold(conservative_m[m]), ships, area, conservative=True)
                            for m in MODES}
            ranked = earlier_score.summarize(obs, ships, area)
            _, new_hits = track_alerts(rows, scenes, threshold(lock_m["cal_recall80"]))
            hits_by_arm[arm] = {day: m['hits'] for day, m in new_hits.items()}
            methods[arm] = dict(locked=ahead, original_thresholds=original_cut, conservative=conservative,
                                retrospective={m: earlier_score.snapshot(obs, ranked[m], ships, area)
                                               for m in ("cal_recall80", "area", "area_precision90")},
                                same_ship_check=turnover(original_hits, new_hits, scenes))
        prior = archived["scopes"][scope]["methods"]["original"]
        for mode in MODES:
            assert methods["original"]["locked"][mode] == prior["locked"][mode]
        for mode in ("cal_recall80", "area", "area_precision90"):
            assert methods["original"]["retrospective"][mode] == prior["retrospective"][mode]
        result[scope] = dict(area_km2=area, known_ships=ships, budget=int(area // 1000),
                             known_identity_diagnostics=diagnostics, methods=methods,
                             paired_focus_same_known_ships_as={k: v == hits_by_arm['paired_focus']
                                                               for k, v in hits_by_arm.items()})
    save(output, dict(lock_digest=sha256(existing).hexdigest(), history_is_development=True,
                      replay_scores_read_rd_only=True, late_observed_focus_used_only_for_pair_diagnostic=True,
                      official_confirmation_scored=False, scopes=result))


def verify(data, project, lock, result, output):
    initial = fit(data, project)
    with TemporaryDirectory(prefix="rd_focus_student_check_") as directory:
        tmp = Path(directory)
        fresh_lock, fresh_result = tmp / "lock.json", tmp / "results.json"
        calibrate(data, project, fresh_lock, initial)
        run_replay(data, project, fresh_lock, fresh_result, initial)
        for known, fresh in [(lock, fresh_lock), (result, fresh_result)]:
            assert audit.ordinary(known).read_bytes() == fresh.read_bytes()
    summary = json.loads(result.read_bytes())
    assert summary["lock_digest"] == sha256(lock.read_bytes()).hexdigest()
    reconciled = 0
    for region in summary["scopes"].values():
        for by_window in region["known_identity_diagnostics"].values():
            for case in by_window.values():
                for m in case["ordering"].values():
                    assert case["pairs"] == m["pairs"] == m["ship_wins"] + m["nonship_wins"] + m["ties"]
                    reconciled += 1
    save(output, dict(replay_exact=True, lock_digest=summary["lock_digest"],
                      results_digest=sha256(result.read_bytes()).hexdigest(), pair_counters=reconciled,
                      official_confirmation_scored=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "replay", "verify"))
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("release", type=Path, default=Path(__file__).resolve().parent, nargs="?")
    args = p.parse_args()
    lock, result = args.release / "lock.json", args.release / "results.json"
    if args.stage == "calibrate":
        calibrate(args.data, args.project, lock)
    elif args.stage == "replay":
        run_replay(args.data, args.project, lock, result)
    else:
        verify(args.data, args.project, lock, result, args.release / "verification.json")
