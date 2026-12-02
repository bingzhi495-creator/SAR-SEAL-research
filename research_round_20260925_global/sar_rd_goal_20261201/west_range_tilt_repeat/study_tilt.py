"""Calibrate the signed-tilt correction in July and replay held-out development dates."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from tilt_model import (AMPLITUDES, ARMS, COMMON_WIDTH, EARLY, HERE, PUBLIC, audit,
                        cover, current_covariance, fit, penalties, read_bank)
from inputs import references, sphere
from study import (EXPECTED_TRAIN_AND_LOCK, RAW, SCOPES, STRICT, changed, earlier_score,
                   original, save, scene_for, track_alerts, turnover)

sys.path.insert(0, str(PUBLIC / "west_facility_conditional"))
from experiment import choose
from focused_teacher_hard_pairs.study import exclusive, group_pairs, ranking

MODES = ("cal_strict", "cal_recall80")
RETRO = ("cal_recall80", "area", "area_precision90")


def recipes(arm):
    return (0.,) if arm == "original" else AMPLITUDES


def correction(bank, models):
    return {"original": np.zeros(len(bank.calls)), **penalties(bank, models)}


def points(marks, ships, area, modes):
    cuts = earlier_score.summarize(marks, ships, area)
    return {mode: earlier_score.snapshot(marks, cuts[mode], ships, area) for mode in modes}


def calibrate(data, project, lock_path):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    models, training = fit(data, project)
    ships, area = EXPECTED_TRAIN_AND_LOCK
    facts = {}
    marks_by_arm = {arm: {w: {} for w in recipes(arm)} for arm in ("original", *ARMS)}
    for day in EARLY:
        bank = read_bank(data, day, "full")
        truth, grid = references(project, data, day)
        coords = sphere(bank.calls, grid)
        facts[day] = dict(counts=dict(Counter(role for role, _ in truth)), coverage=cover(bank))
        for arm, penalty in correction(bank, models).items():
            for w in recipes(arm):
                calls = changed(bank.calls, penalty, w)
                messages = [(float(s), pos, 0) for s, pos in zip(calls[:, 0], coords, strict=True)]
                out, merged = mark_scene(truth, messages)
                assert not merged and len(out) == len(calls)
                marks_by_arm[arm][w][day] = out
    assert sum(x["counts"]["ship"] for x in facts.values()) == ships
    trials = {arm: [dict(strength=w, **points(marks, ships, area, MODES)) for w, marks in by_width.items()]
              for arm, by_width in marks_by_arm.items()}
    locked = {arm: {mode: choose(attempts, mode) for mode in MODES} for arm, attempts in trials.items()}
    fixed = {arm: next(row["cal_recall80"] for row in attempts
                       if row["strength"] == (0. if arm == "original" else COMMON_WIDTH))
             for arm, attempts in trials.items()}
    old = audit.read(PUBLIC / "dense_polar_channels/calibration.json")["aligned"]["locked"]
    for mode in MODES:
        for key in ("threshold", "breakdown"):
            assert locked["original"][mode]["point"][key] == old[mode][key]
    save(lock_path, dict(ship_references=ships, area_km2=area, counts_and_coverage=facts,
                         training=training, trials=trials, locked=locked, at_common_width=fixed,
                         late_labels_before_freeze=False, scored_formal_confirmation=False))


def hard_identity(bank, truth, origin, corrections):
    rows, ship = exclusive(bank.calls, truth, origin)
    ready = bank.ready[rows]
    pairs = [group_pairs(bank.calls[rows, 0], ship, ready & (bank.swath[rows] == beam), .15)
             for beam in (1, 2, 3)]
    pos = rows[np.concatenate([p for p, _ in pairs])]
    neg = rows[np.concatenate([n for _, n in pairs])]
    assert np.all(bank.swath[pos] == bank.swath[neg])
    assert np.all(abs(bank.calls[pos, 0] - bank.calls[neg, 0]) <= .15000001)
    selected = np.r_[pos, neg]
    a, b = np.arange(len(pos)), np.arange(len(pos), len(selected))
    extra = {}
    for name in ("unsigned_repeat", "true_repeat", "wrong_frequency", "matched_donor"):
        values = current_covariance(bank, selected, name)
        extra[name] = dict(same_pol=ranking(values[:, 0], a, b),
                           cross_pol=ranking(values[:, 1], a, b))
    return dict(supported_ship=int((ship & ready).sum()), supported_nonship=int((~ship & ready).sum()),
                pairs_by_swath=[len(p) for p, _ in pairs], statistics=extra,
                reranking={arm: ranking(changed(bank.calls, penalty, COMMON_WIDTH)[:, 0], pos, neg)
                           for arm, penalty in corrections.items()})


def scoring(rows):
    return {day: [item[:2] for item in marks] for day, marks in rows.items()}


def replay(data, project, lock_path, result_path):
    lock = audit.read(lock_path)
    assert not lock["late_labels_before_freeze"] and not lock["scored_formal_confirmation"]
    models, training = fit(data, project)
    assert training == lock["training"]
    totals = {}
    for scope, (area, ships) in SCOPES.items():
        scenes, bank_by_day, corrections_by_day, facts = {}, {}, {}, {}
        for day in audit.DAYS:
            bank = read_bank(data, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scenes[day] = scene_for(bank.calls, truth, origin)
            bank_by_day[day] = bank
            corrections_by_day[day] = correction(bank, models)
            facts[day] = dict(coverage=cover(bank))
        assert sum(len(s.ship_ids) for s in scenes.values()) == ships
        raw = {day: scene.mark(bank_by_day[day].calls) for day, scene in scenes.items()}
        _, original_hits = track_alerts(raw, scenes, RAW)
        results = {}
        for arm, locks in lock["locked"].items():
            cache = {}

            def marked(width):
                if width not in cache:
                    cache[width] = {day: scenes[day].mark(changed(bank.calls, corrections_by_day[day][arm], width))
                                    for day, bank in bank_by_day.items()}
                return cache[width]

            locked, by_original_cut, changes = {}, {}, {}
            for mode in MODES:
                w = locks[mode]["strength"]
                point = locks[mode]["point"]
                cut = point["threshold"] if point is not None else None
                collection = marked(w)
                rows = scoring(collection)
                locked[mode] = earlier_score.snapshot(rows, cut, ships, area)
                by_original_cut[mode] = earlier_score.snapshot(rows, RAW if mode == MODES[1] else STRICT, ships, area)
                if mode == MODES[1]:
                    retro = points(rows, ships, area, RETRO)
                    _, selected = track_alerts(collection, scenes, cut)
                    changes = turnover(original_hits, selected, scenes)
            fixed = marked(0. if arm == "original" else COMMON_WIDTH)
            fixed_rows = scoring(fixed)
            july_cut = lock["at_common_width"][arm]["threshold"]
            results[arm] = dict(locked=locked, by_original_cut=by_original_cut,
                                retrospective=retro, turnover=changes,
                                common_at_original_high=earlier_score.snapshot(fixed_rows, RAW, ships, area),
                                common_at_july_high=earlier_score.snapshot(fixed_rows, july_cut, ships, area),
                                retrospective_common=points(fixed_rows, ships, area, RETRO))
        old = audit.read(PUBLIC / "west_native_window_transfer/results.json")["scopes"][scope]["methods"]["original"]
        assert all(results["original"]["locked"][m] == old["locked"][m] for m in MODES)
        for day in audit.DAYS:
            origin = audit.origin(data, day, original(data, day, "full"))
            facts[day]["matched_identity_pairs"] = hard_identity(bank_by_day[day], scenes[day].events, origin,
                                                                  corrections_by_day[day])
        totals[scope] = dict(ship_references=ships, area_km2=area, budget=int(area // 1000),
                             per_day=facts, methods=results)
    digest = sha256(audit.ordinary(lock_path).read_bytes()).hexdigest()
    save(result_path, dict(july_lock_sha256=digest, scored_formal_confirmation=False,
                           retained_all_original_candidates_and_geometry=True, scopes=totals))


def verify(data, project):
    with TemporaryDirectory(prefix="rd_range_tilt_check_") as directory:
        a, b = (Path(directory) / n for n in ("lock.json", "results.json"))
        calibrate(data, project, a)
        replay(data, project, a, b)
        hashes = {}
        for path in (a, b):
            value = path.read_bytes()
            assert value == (HERE / path.name).read_bytes()
            hashes[path.name] = sha256(value).hexdigest()
    save(HERE / "verification.json", dict(byte_identical_refit_and_replay=True, sha256=hashes,
                                          baseline_original_workpoints_reproduced=True,
                                          scored_formal_confirmation=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("calibrate", "replay", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    lock = HERE / "lock.json"
    if args.step == "calibrate":
        calibrate(args.data, args.project, lock)
    elif args.step == "replay":
        replay(args.data, args.project, lock, HERE / "results.json")
    else:
        verify(args.data, args.project)

