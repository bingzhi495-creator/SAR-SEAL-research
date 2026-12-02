"""Calibrate current-only coverage and shape once, then score the two historical dates."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from small_head import FIXED, HERE, MODES as HEADS, PUBLIC, WIDTHS, current_inputs, fit, penalties
from extract_current import FORMER, ORIGINAL_HIGH, audit
from study_change import (EARLY, EXPECTED_TRAIN_AND_LOCK, LATE, MODES, RETRO, SCOPES, STRICT, choose,
                          earlier_score, original, points, rank_inputs, references, save, scene_for,
                          sphere, track_alerts, turnover, two_dates)
from study import changed
sys.path.insert(0, str(PUBLIC))
from focused_teacher_hard_pairs.study import exclusive, group_pairs, ranking

ACTIVE = ("old3", "common_current", "current", *HEADS)
ARMS = ("original", "catalogue", *ACTIVE, *("catalogue_" + a for a in ACTIVE))


def strength_options(arm):
    return (0.,) if arm in ("original", "catalogue") else WIDTHS


def contribution(arm):
    if arm == "catalogue":
        return "original"
    return arm.removeprefix("catalogue_")


def adjust(calls, correction, catalog, arm, width):
    use = changed(calls, correction[contribution(arm)], width)
    return use[~catalog] if arm.startswith("catalogue") else use


def measure_notes(bank):
    high = bank.calls[:, 0] >= ORIGINAL_HIGH
    return dict(total=len(bank.calls), prior_three_date=int(bank.old_ready.sum()),
                single_current=int(bank.ready.sum()), local_common=int(bank.pair_ready.sum()),
                single_only=int((bank.ready & ~bank.old_ready).sum()),
                prior_only=int((bank.old_ready & ~bank.ready).sum()), original_high=int(high.sum()),
                single_current_high=int((bank.ready & high).sum()), local_common_high=int((bank.pair_ready & high).sum()),
                prior_three_date_high=int((bank.old_ready & high).sum()),
                single_only_high=int((bank.ready & ~bank.old_ready & high).sum()))


def calibrate(data, project, path):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    models, receipt = fit(data, project)
    n, area = EXPECTED_TRAIN_AND_LOCK
    selection = {arm: {w: {} for w in strength_options(arm)} for arm in ARMS}
    observations = {}
    for day in EARLY:
        bank = current_inputs(data, project, day, "full")
        truth, grid = references(project, data, day)
        xyz = sphere(bank.calls, grid)
        loc = dict(zip(map(tuple, bank.calls[:, 1:]), xyz, strict=True))
        cat = two_dates(project, xyz)
        local = penalties(bank, models)
        observations[day] = dict(coverage=measure_notes(bank), truth_roles=dict(Counter(k for k, _ in truth)))
        for arm, widths in selection.items():
            for w in widths:
                use = adjust(bank.calls, local, cat, arm, w)
                marks, merged = mark_scene(truth, [(float(z), loc[r, c], 0) for z, r, c in use])
                assert len(marks) == len(use) and merged == 0
                widths[w][day] = marks
    assert sum(q["truth_roles"]["ship"] for q in observations.values()) == n
    trials = {arm: [dict(strength=w, **points(q, n, area, MODES)) for w, q in table.items()]
              for arm, table in selection.items()}
    gate = {arm: {k: choose(trial, k) for k in MODES} for arm, trial in trials.items()}
    universal = {arm: next(row["cal_recall80"] for row in table
                           if row["strength"] == (0. if len(table) == 1 else FIXED))
                 for arm, table in trials.items()}
    former = audit.read(FORMER / "lock.json")
    for arm, previous in (("original", "original"), ("catalogue", "catalogue"), ("old3", "weak_current")):
        assert gate[arm] == former["selected"][previous], f"Prior {arm} lock mismatch"
    old_combo = audit.read(FORMER / "combination_exploration.json")
    assert universal["catalogue_old3"] == old_combo["newly_selected_july_points"]["cal_recall80"]
    save(path, dict(ship_references=n, area_km2=area, daily=observations, model=receipt,
                    locked=gate, fixed_width=FIXED, fixed_width_july_high=universal,
                    trials=trials, late_labels_before_lock=False, formal_confirmation_scored=False))


def selected_by_role(scene, bank):
    roles = {}
    for z, role, _, idx in scene.mark(bank.calls):
        if z < ORIGINAL_HIGH:
            break
        row = roles.setdefault(role, Counter())
        row["all"] += 1
        row["old_ready"] += int(bank.old_ready[idx])
        row["new_ready"] += int(bank.ready[idx])
        row["new_without_old"] += int(bank.ready[idx] and not bank.old_ready[idx])
        row["pair_ready"] += int(bank.pair_ready[idx])
    return {k: dict(v) for k, v in roles.items()}


def paired(bank, scores, truth, origin):
    rows, ship = exclusive(bank.calls, truth, origin)
    ready = bank.pair_ready[rows]
    p, n = group_pairs(bank.calls[rows, 0], ship, ready, .15)
    pos, neg = rows[p], rows[n]
    stats = {arm: ranking(changed(bank.calls, scores[arm], FIXED)[:, 0], pos, neg)
             for arm in ("original", "current", *HEADS)}
    return dict(pairs=len(pos), available=int(ready.sum()), results=stats,
                median_current_peak_absolute_gap_db=float(np.median(abs(bank.base[pos, 0] - bank.base[neg, 0])))
                if len(pos) else None)


def replay(data, project, lock_path, output):
    lock = audit.read(lock_path)
    assert not lock["late_labels_before_lock"] and not lock["formal_confirmation_scored"]
    models, receipt = fit(data, project)
    assert lock["model"] == receipt
    old_results = audit.read(FORMER / "results.json")["scopes"]
    earlier_combo = audit.read(FORMER / "combination_exploration.json")["scopes"]
    states = {}
    for scope, (area, n) in SCOPES.items():
        group, rows, daily, observed = {}, {}, {}, {}
        for day in LATE:
            bank = current_inputs(data, project, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(bank.calls, truth, origin)
            score = penalties(bank, models)
            group[day], rows[day] = scene, (bank.calls, score, two_dates(project, scene.positions))
            observed[day] = scene.mark(bank.calls)
            daily[day] = dict(coverage=measure_notes(bank), original_high_by_role=selected_by_role(scene, bank),
                              near_score_known_pairs=paired(bank, score, truth, origin))
        assert sum(len(scene.ship_ids) for scene in group.values()) == n
        _, before = track_alerts(observed, group, ORIGINAL_HIGH)
        out = {}
        for arm in ARMS:
            cache = {}

            def callset(w):
                if w not in cache:
                    cache[w] = {d: group[d].mark(adjust(calls, p, cat, arm, w)) for d, (calls, p, cat) in rows.items()}
                return cache[w]

            locked, same, diagnostics, identity = {}, {}, None, None
            for k, spec in lock["locked"][arm].items():
                collection = callset(spec["strength"])
                vals = rank_inputs(collection)
                cut = None if spec["point"] is None else spec["point"]["threshold"]
                locked[k] = earlier_score.snapshot(vals, cut, n, area)
                same[k] = earlier_score.snapshot(vals, STRICT if k == "cal_strict" else ORIGINAL_HIGH, n, area)
                if k == "cal_recall80":
                    _, after = track_alerts(collection, group, cut)
                    identity = turnover(before, after, group)
                    diagnostics = points(vals, n, area, RETRO)
            w = FIXED if len(strength_options(arm)) > 1 else 0.
            fixed_rows = rank_inputs(callset(w))
            old = lock["fixed_width_july_high"][arm]
            cut = None if old is None else old["threshold"]
            out[arm] = dict(locked=locked, at_original_cut=same, retrospect=diagnostics, turnover=identity,
                            fixed05_at_original_high=earlier_score.snapshot(fixed_rows, ORIGINAL_HIGH, n, area),
                            fixed05_at_july_high=earlier_score.snapshot(fixed_rows, cut, n, area),
                            fixed05_retrospect=points(fixed_rows, n, area, RETRO))
        for arm, baseline in (("original", "original"), ("old3", "weak_current"), ("catalogue", "catalogue")):
            assert out[arm]["locked"] == old_results[scope]["methods"][baseline]["locked"]
        assert out["catalogue_old3"]["fixed05_at_july_high"] == earlier_combo[scope]["at_july_threshold"]
        assert out["catalogue_old3"]["fixed05_retrospect"] == earlier_combo[scope]["retrospective"]
        states[scope] = dict(reference_ships=n, area_km2=area, extra_budget=int(area // 1000), daily=daily, methods=out)
    save(output, dict(july_lock_sha256=sha256(audit.ordinary(lock_path).read_bytes()).hexdigest(),
                      candidate_pool_unchanged=True, formal_confirmation_scored=False, scopes=states))


def verify(data, project):
    with TemporaryDirectory(prefix="rd_current_check_") as directory:
        a, b = (Path(directory) / name for name in ("lock.json", "results.json"))
        calibrate(data, project, a)
        replay(data, project, a, b)
        proof = {}
        for path in (a, b):
            assert path.read_bytes() == (HERE / path.name).read_bytes()
            proof[path.name] = sha256(path.read_bytes()).hexdigest()
    save(HERE / "verification.json", dict(byte_identical_refit_and_replay=True, digests=proof,
                                          prior_three_date_and_combined_reproduced=True, formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "replay", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    lock = HERE / "lock.json"
    if args.phase == "calibrate":
        calibrate(args.data, args.project, lock)
    elif args.phase == "replay":
        replay(args.data, args.project, lock, HERE / "results.json")
    else:
        verify(args.data, args.project)

