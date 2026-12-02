"""Freeze July settings and evaluate exactly the same RD proposals in late development."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from fit_budget import EARLY, HERE, LATE, ORIGINAL_HIGH, PUBLIC, audit, corrections, digest, load_models, open_bank, save, training_manifest

EDGE = PUBLIC / "west_grd_tile_recovery"
sys.path.insert(0, str(EDGE))
from study_edge import (
    EXPECTED_TRAIN_AND_LOCK, MODES, RETRO, SCOPES, STRICT, choose, earlier_score, original,
    points, rank_inputs, references, scene_for, sphere, track_alerts, turnover, two_dates,
)

WIDTHS = (0., .25, .5, .75, 1.)
BASELINES = ("original", "catalogue")


def names(models):
    names = tuple(models[2])
    return (*BASELINES, *names, *("catalogue_" + x for x in names))


def widths(arm):
    return (0.,) if arm in BASELINES else WIDTHS


def move(calls, shift, on_catalogue, arm, width):
    base = "original" if arm == "catalogue" else arm.removeprefix("catalogue_")
    a = calls.copy()
    if width:
        a[:, 0] += width * shift[base]
    return a[~on_catalogue] if arm.startswith("catalogue") else a


def coverage(bank):
    high = bank.calls[:, 0] >= ORIGINAL_HIGH
    return dict(candidates=len(high), measured=int(bank.valid.sum()), high_total=int(high.sum()),
                high_measured=int(np.sum(bank.valid & high)))


def calibrate(data, project, lock_path):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    models = load_models(data)
    arms = names(models)
    ships, area = EXPECTED_TRAIN_AND_LOCK
    marked = {arm: {w: {} for w in widths(arm)} for arm in arms}
    early = {}
    for day in EARLY:
        b = open_bank(data, project, day, "full")
        truth, grid = references(project, data, day)
        xyz = sphere(b.calls, grid)
        lookup = dict(zip(map(tuple, b.calls[:, 1:]), xyz, strict=True))
        historical = two_dates(project, xyz)
        change = corrections(b, models)
        early[day] = dict(roles=dict(Counter(role for role, _ in truth)), coverage=coverage(b))
        for arm in arms:
            for w in widths(arm):
                proposals = move(b.calls, change, historical, arm, w)
                tags, merged = mark_scene(truth, [(float(z), lookup[r, c], 0) for z, r, c in proposals])
                assert not merged and len(tags) == len(proposals)
                marked[arm][w][day] = tags
    assert sum(x["roles"]["ship"] for x in early.values()) == ships
    trials = {arm: [dict(strength=w, **points(every, ships, area, MODES)) for w, every in arms.items()]
              for arm, arms in marked.items()}
    locked = {arm: {mode: choose(cases, mode) for mode in MODES} for arm, cases in trials.items()}
    old = audit.read(EDGE / "lock.json")["locked"]
    for baseline in BASELINES:
        assert locked[baseline] == old[baseline]
    save(lock_path, dict(calibration_references=ships, area_km2=area, early=early, trials=trials, locked=locked,
                         training_sha256=training_manifest(), late_labels_before_lock=False,
                         formal_confirmation_scored=False))


def evaluate_one(arm, points_locked, day_rows, scenes, n, area, old_hits):
    def mark(w):
        return {d: scenes[d].mark(move(calls, shift, hist, arm, w))
                for d, (calls, shift, hist) in day_rows.items()}

    locked, old_cut_after_cal, retro = {}, {}, None
    retained = None
    for mode, item in points_locked.items():
        rows = mark(item["strength"])
        state = item["point"]
        threshold = None if state is None else state["threshold"]
        marks = rank_inputs(rows)
        locked[mode] = earlier_score.snapshot(marks, threshold, n, area)
        old_cut_after_cal[mode] = earlier_score.snapshot(marks, STRICT if mode == "cal_strict" else ORIGINAL_HIGH,
                                                         n, area)
        if mode == "cal_recall80":
            retro = points(marks, n, area, RETRO)
            _, got = track_alerts(rows, scenes, threshold)
            retained = turnover(old_hits, got, scenes)
    fixed = {}
    for w in (.5, 1.):
        rows = mark(w)
        marks = rank_inputs(rows)
        _, got = track_alerts(rows, scenes, ORIGINAL_HIGH)
        fixed[str(w)] = dict(at_original_high=earlier_score.snapshot(marks, ORIGINAL_HIGH, n, area),
                             retrospective=points(marks, n, area, RETRO),
                             turnover_vs_original=turnover(old_hits, got, scenes))
    return dict(locked=locked, by_original_cut=old_cut_after_cal, retrospective=retro, turnover=retained, fixed=fixed)


def replay(data, project, lock_file, result_file):
    lock = audit.read(lock_file)
    assert lock["late_labels_before_lock"] is False and lock["formal_confirmation_scored"] is False
    assert training_manifest() == lock["training_sha256"]
    models = load_models(data)
    older = audit.read(EDGE / "results.json")["scopes"]
    out = {}
    for scope, (area, n) in SCOPES.items():
        day_rows, scenes, unedited, info = {}, {}, {}, {}
        for day in LATE:
            bank = open_bank(data, project, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(bank.calls, truth, origin)
            scenes[day] = scene
            unedited[day] = scene.mark(bank.calls)
            day_rows[day] = bank.calls, corrections(bank, models), two_dates(project, scene.positions)
            info[day] = coverage(bank)
        assert sum(len(s.ship_ids) for s in scenes.values()) == n
        _, old_hits = track_alerts(unedited, scenes, ORIGINAL_HIGH)
        methods = {arm: evaluate_one(arm, lock["locked"][arm], day_rows, scenes, n, area, old_hits)
                   for arm in names(models)}
        for baseline in BASELINES:
            actual = methods[baseline]
            before = older[scope]["methods"][baseline]
            assert actual["locked"] == before["locked"] and actual["retrospective"] == before["retrospective"]
        out[scope] = dict(ship_references=n, area_km2=area, extra_budget=int(area//1000), by_day=info, methods=methods)
    save(result_file, dict(july_lock_sha256=digest(lock_file), scopes=out, same_candidate_geometry=True,
                           formal_confirmation_scored=False))


def verify(data, project):
    with TemporaryDirectory(prefix="rd_milp_replay_") as tmp:
        a, b = (Path(tmp) / x for x in ("lock.json", "results.json"))
        calibrate(data, project, a)
        assert a.read_bytes() == (HERE / a.name).read_bytes()
        replay(data, project, a, b)
        assert b.read_bytes() == (HERE / b.name).read_bytes()
        save(HERE / "verification.json", dict(identical_workpoint_and_replay_using_verified_training=True,
                                               hashes={x.name: digest(x) for x in (a,b)},
                                               reproduced_original_and_catalogue=True,
                                               formal_confirmation_scored=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("calibrate", "replay", "verify"))
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    a = p.parse_args()
    lock = HERE / "lock.json"
    if a.phase == "calibrate":
        calibrate(a.data, a.project, lock)
    elif a.phase == "replay":
        replay(a.data, a.project, lock, HERE / "results.json")
    else:
        verify(a.data, a.project)
