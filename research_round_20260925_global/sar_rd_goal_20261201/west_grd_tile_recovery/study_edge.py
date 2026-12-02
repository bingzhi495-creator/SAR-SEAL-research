"""Freeze tile-edge GRD correction widths and replay identical maritime candidates."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from extract_edge import FORMER, HERE, LATE, LAYERS, ORIGINAL_HIGH, PUBLIC, READ_FLOOR, read_calls
sys.path.insert(0, str(PUBLIC / "west_grd_novelty"))
from study_change import (EARLY, EXPECTED_TRAIN_AND_LOCK, MODES, RETRO, SCOPES, STRICT, audit, changed, choose,
                          earlier_score, original, points, rank_inputs, references, save, scene_for, sphere,
                          track_alerts, turnover, two_dates)

FROZEN_WIDTH = 1.
GRID = (0., .25, .5, 1., 2.)
ACTIVE = ("guard3", "guard1_restore", "halo_restore", "guard1_refresh", "halo_refresh")
ARMS = ("original", "catalogue", *ACTIVE, *("catalogue_" + mode for mode in ACTIVE))


@dataclass
class EdgeBank:
    calls: np.ndarray
    ready: dict
    peak: dict


def read_bank(data, project, day, scope):
    f = audit.ordinary(data / HERE.name / f"{day}_edge.npz")
    with np.load(f, allow_pickle=False) as archive:
        calls = archive[f"{scope}_calls"]
        masks = {mode: archive[f"{scope}_{mode}_ready"] for mode in LAYERS}
        peaks = {mode: archive[f"{scope}_{mode}_peak"] for mode in LAYERS}
    expected, _, _ = read_calls(data, project, day, scope)
    np.testing.assert_array_equal(calls, expected)
    for mode in LAYERS:
        good, peak = masks[mode], peaks[mode]
        assert good.shape == peak.shape == (len(calls),) and good.dtype == bool
        assert np.isfinite(peak[good]).all() and np.isnan(peak[~good]).all()
        assert np.all(calls[good, 0] >= READ_FLOOR)
    assert np.all(masks["guard3"] <= masks["guard1"]) and np.all(masks["guard1"] <= masks["halo"])
    return EdgeBank(calls, masks, peaks)


def penalty(bank):
    parts = {k: np.where(bank.ready[k], np.clip((8. - bank.peak[k]) / 8., 0., 1.), 0.) for k in LAYERS}
    base = parts["guard3"]
    ans = {"original": np.zeros(len(base)), "guard3": base}
    for mode in LAYERS[1:]:
        ans[mode + "_restore"] = np.where(bank.ready["guard3"], base, parts[mode])
        ans[mode + "_refresh"] = parts[mode]
        np.testing.assert_array_equal(ans[mode + "_restore"][bank.ready["guard3"]], base[bank.ready["guard3"]])
    assert all(np.isfinite(p).all() and np.all((p >= 0.) & (p <= 1.)) for p in ans.values())
    return ans


def widths(arm):
    return (0.,) if arm in ("original", "catalogue") else GRID


def adjust(calls, scores, catalogue, arm, width):
    key = "original" if arm == "catalogue" else arm.removeprefix("catalogue_")
    score = changed(calls, scores[key], width)
    return score[~catalogue] if arm.startswith("catalogue") else score


def cover(bank):
    high = bank.calls[:, 0] >= ORIGINAL_HIGH
    return {mode: dict(ready=int(valid.sum()), ready_at_original_high=int((high & valid).sum()))
            for mode, valid in bank.ready.items()}


def calibrate(data, project, output):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    n, area = EXPECTED_TRAIN_AND_LOCK
    scored = {arm: {w: {} for w in widths(arm)} for arm in ARMS}
    notes = {}
    for day in EARLY:
        bank = read_bank(data, project, day, "full")
        truth, grid = references(project, data, day)
        xyz = sphere(bank.calls, grid)
        hist = two_dates(project, xyz)
        positions = dict(zip(map(tuple, bank.calls[:, 1:]), xyz, strict=True))
        scores = penalty(bank)
        notes[day] = dict(coverage=cover(bank), reference_roles=dict(Counter(k for k, _ in truth)))
        for arm, settings in scored.items():
            for w in settings:
                calls = adjust(bank.calls, scores, hist, arm, w)
                marks, merged = mark_scene(truth, [(float(z), positions[r, c], 0) for z, r, c in calls])
                assert len(marks) == len(calls) and merged == 0
                settings[w][day] = marks
    assert sum(x["reference_roles"]["ship"] for x in notes.values()) == n
    trials = {name: [dict(strength=w, **points(rec, n, area, MODES)) for w, rec in values.items()]
              for name, values in scored.items()}
    points_locked = {name: {k: choose(table, k) for k in MODES} for name, table in trials.items()}
    old = audit.read(FORMER / "lock.json")["locked"]
    previous = {"original": "original", "catalogue": "catalogue",
                "guard3": "current", "catalogue_guard3": "catalogue_current"}
    for arm, key in previous.items():
        assert points_locked[arm] == old[key], (arm, points_locked[arm], old[key])
    common = {a: next(entry["cal_recall80"] for entry in record if entry["strength"] == (
        0. if len(record) == 1 else FROZEN_WIDTH)) for a, record in trials.items()}
    save(output, dict(known_ship_references=n, area_km2=area, early=notes, locked=points_locked,
                      selections=trials, fixed_width=FROZEN_WIDTH, same_width_high=common,
                      late_labels_before_lock=False, formal_confirmation_scored=False))


def high_added(bank, scene):
    roles = {}
    for z, state, _, row in scene.mark(bank.calls):
        if z < ORIGINAL_HIGH:
            break
        record = roles.setdefault(state, Counter())
        record["original"] += 1
        for mode, ok in bank.ready.items():
            record[f"{mode}_ready"] += int(ok[row])
    return {k: dict(v) for k, v in roles.items()}


def replay(data, project, lock_path, output):
    lock = audit.read(lock_path)
    assert not lock["late_labels_before_lock"] and not lock["formal_confirmation_scored"]
    old = audit.read(FORMER / "results.json")["scopes"]
    totals = {}
    for scope, (area, n) in SCOPES.items():
        scenes, bank_inputs, observed, info = {}, {}, {}, {}
        for day in LATE:
            bank = read_bank(data, project, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            refs = audit.references(project, data, day, origin)[scope]
            scene = scene_for(bank.calls, refs, origin)
            scenes[day] = scene
            bank_inputs[day] = bank.calls, penalty(bank), two_dates(project, scene.positions)
            observed[day] = scene.mark(bank.calls)
            info[day] = dict(coverage=cover(bank), role_counts_at_original_high=high_added(bank, scene))
        assert sum(len(s.ship_ids) for s in scenes.values()) == n
        _, base = track_alerts(observed, scenes, ORIGINAL_HIGH)
        result = {}
        for arm in ARMS:
            memo = {}

            def get(w):
                if w not in memo:
                    memo[w] = {d: scenes[d].mark(adjust(c, s, h, arm, w)) for d, (c, s, h) in bank_inputs.items()}
                return memo[w]

            locked, at_original, retro, changes = {}, {}, None, None
            for mode, spec in lock["locked"][arm].items():
                rows = get(spec["strength"])
                cut = None if spec["point"] is None else spec["point"]["threshold"]
                scores = rank_inputs(rows)
                locked[mode] = earlier_score.snapshot(scores, cut, n, area)
                at_original[mode] = earlier_score.snapshot(scores, STRICT if mode == "cal_strict" else ORIGINAL_HIGH, n, area)
                if mode == "cal_recall80":
                    retro = points(scores, n, area, RETRO)
                    _, following = track_alerts(rows, scenes, cut)
                    changes = turnover(base, following, scenes)
            fixed = rank_inputs(get(0. if len(widths(arm)) == 1 else FROZEN_WIDTH))
            point = lock["same_width_high"][arm]
            cut = None if point is None else point["threshold"]
            result[arm] = dict(locked=locked, at_original=at_original, retrospective=retro, turnover=changes,
                               width1_original_high=earlier_score.snapshot(fixed, ORIGINAL_HIGH, n, area),
                               width1_july_high=earlier_score.snapshot(fixed, cut, n, area),
                               width1_retrospective=points(fixed, n, area, RETRO))
        for arm, key in (("original", "original"), ("catalogue", "catalogue"),
                         ("guard3", "current"), ("catalogue_guard3", "catalogue_current")):
            before = old[scope]["methods"][key]
            assert result[arm]["locked"] == before["locked"]
            assert result[arm]["retrospective"] == before["retrospect"]
        totals[scope] = dict(area_km2=area, ship_references=n, extra_budget=int(area // 1000), by_day=info, methods=result)
    digest = sha256(audit.ordinary(lock_path).read_bytes()).hexdigest()
    save(output, dict(july_lock_sha256=digest, candidate_pool_unchanged=True, formal_confirmation_scored=False, scopes=totals))


def verify_same_ships(data, project, lock):
    retained = {}
    for scope in SCOPES:
        retained[scope] = {}
        for day in LATE:
            bank = read_bank(data, project, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(bank.calls, truth, origin)
            history = two_dates(project, scene.positions)
            correction = penalty(bank)
            states = []
            for arm in ("catalogue_guard3", "catalogue_halo_restore"):
                item = lock["locked"][arm]["cal_recall80"]
                values = adjust(bank.calls, correction, history, arm, item["strength"])
                found = scene.mark(values)
                keep = [x for x in found if x[0] >= item["point"]["threshold"]]
                states.append(({key for _, role, key, _ in keep if role == "tp"}, {i for _, _, _, i in keep}))
            (old_ship, old_alerts), (new_ship, new_alerts) = states
            assert new_ship == old_ship and new_alerts <= old_alerts
            retained[scope][day] = len(new_ship)
    return retained


def verify(data, project):
    with TemporaryDirectory(prefix="rd_grd_edge_replay_") as tmp:
        a, b = (Path(tmp) / s for s in ("lock.json", "results.json"))
        calibrate(data, project, a)
        replay(data, project, a, b)
        checks = {}
        for p in (a, b):
            raw = p.read_bytes()
            assert (HERE / p.name).read_bytes() == raw
            checks[p.name] = sha256(raw).hexdigest()
    save(HERE / "verification.json", dict(byte_identical_calibration_and_replay=True, sha256=checks,
                                          reproduced_prior_single_date_workpoints=True,
                                          exact_retained_ships_after_supplement=verify_same_ships(data, project, audit.read(HERE / "lock.json")),
                                          formal_confirmation_scored=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("calibrate", "replay", "verify"))
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    x = cli.parse_args()
    lock = HERE / "lock.json"
    if x.phase == "calibrate":
        calibrate(x.data, x.project, lock)
    elif x.phase == "replay":
        replay(x.data, x.project, lock, HERE / "results.json")
    else:
        verify(x.data, x.project)

