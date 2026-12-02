"""Lock July operating points for recurrent pre-July GRD scatterers."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
EDGE = HERE.parent / "west_grd_tile_recovery"
sys.path.insert(0, str(EDGE))
from study_edge import (
    EARLY, EXPECTED_TRAIN_AND_LOCK, GRID, LATE, MODES, ORIGINAL_HIGH, RETRO, SCOPES, STRICT,
    adjust, audit, choose, earlier_score, original, points, rank_inputs, references,
    save, scene_for, sphere, track_alerts, turnover, two_dates,
)
from sites_bank import read_bank

ACTIVE = ("base_current", "two_history", "four_history", "rotated_history")
ARMS = ("original", "catalogue", *ACTIVE, *("catalogue_" + arm for arm in ACTIVE))
FIXED_WIDTHS = (.5, 1.)
LEGACY = {"original": "original", "catalogue": "catalogue", "base_current": "halo_refresh",
          "catalogue_base_current": "catalogue_halo_refresh"}


def widths(arm):
    return (0.,) if arm in ("original", "catalogue") else GRID


def current_arm(arm):
    return "catalogue_base_current" if arm.startswith("catalogue") else "base_current"


def bank(data, project, day, scope):
    calls, penalties, coverage = read_bank(data, project, day, scope)
    np.testing.assert_array_equal(calls, original(data, day, scope))
    assert set(penalties) == {"original", *ACTIVE}
    assert all(p.shape == (len(calls),) and np.all((0. <= p) & (p <= 1.)) for p in penalties.values())
    assert np.all(penalties["original"] == 0.)
    return calls, penalties, coverage


def cutoff(point):
    return None if point is None else point["threshold"]


def calibrate(data, project, output):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    n, area = EXPECTED_TRAIN_AND_LOCK
    scored = {arm: {width: {} for width in widths(arm)} for arm in ARMS}
    early = {}
    for day in EARLY:
        calls, penalties, coverage = bank(data, project, day, "full")
        truth, grid = references(project, data, day)
        xyz = sphere(calls, grid)
        history = two_dates(project, xyz)
        coordinates = dict(zip(map(tuple, calls[:, 1:]), xyz, strict=True))
        early[day] = dict(coverage=coverage, reference_roles=dict(Counter(role for role, _ in truth)))
        for arm, settings in scored.items():
            for width in settings:
                corrected = adjust(calls, penalties, history, arm, width)
                marked, merged = mark_scene(truth, [(float(z), coordinates[r, c], 0) for z, r, c in corrected])
                assert not merged and len(marked) == len(corrected)
                settings[width][day] = marked
    assert sum(v["reference_roles"]["ship"] for v in early.values()) == n
    trials = {arm: [dict(strength=w, **points(daily, n, area, MODES)) for w, daily in study.items()]
              for arm, study in scored.items()}
    locked = {arm: {mode: choose(options, mode) for mode in MODES} for arm, options in trials.items()}
    fixed = {str(w): {arm: next(t["cal_recall80"] for t in options if t["strength"] == (
        0. if len(options) == 1 else w)) for arm, options in trials.items()} for w in FIXED_WIDTHS}
    previous = audit.read(EDGE / "lock.json")
    for arm, earlier in LEGACY.items():
        assert locked[arm] == previous["locked"][earlier], arm
        earlier_widths = previous["selections"][earlier]
        for w in FIXED_WIDTHS:
            point = next(t["cal_recall80"] for t in earlier_widths if t["strength"] == (
                0. if len(earlier_widths) == 1 else w))
            assert fixed[str(w)][arm] == point, (arm, w)
    save(output, dict(ship_references=n, area_km2=area, early=early, trials=trials,
                      locked=locked, fixed_width_early_high=fixed,
                      late_labels_before_lock=False, formal_confirmation_scored=False))


def change_by_role(marked, penalties):
    table = {}
    baseline = penalties["base_current"]
    for score, role, _, idx in marked:
        if score < ORIGINAL_HIGH:
            break
        row = table.setdefault(role, Counter())
        row["original"] += 1
        for mode in ACTIVE[1:]:
            row[f"{mode}_more_suppression"] += int(penalties[mode][idx] > baseline[idx])
            row[f"{mode}_less_suppression"] += int(penalties[mode][idx] < baseline[idx])
    return {role: dict(row) for role, row in table.items()}


def marked_arm(scenes, day_rows, arm, width):
    return {day: scenes[day].mark(adjust(calls, scores, history, arm, width))
            for day, (calls, scores, history) in day_rows.items()}


def evaluate_arm(arm, lock, scenes, day_rows, raw_hits, baseline_fixed, n, area):
    memo = {}

    def tagged(w):
        if w not in memo:
            memo[w] = marked_arm(scenes, day_rows, arm, w)
        return memo[w]

    locked, at_original = {}, {}
    for mode in MODES:
        spec = lock["locked"][arm][mode]
        rows = tagged(spec["strength"])
        cut = cutoff(spec["point"])
        marks = rank_inputs(rows)
        locked[mode] = earlier_score.snapshot(marks, cut, n, area)
        at_original[mode] = earlier_score.snapshot(marks, STRICT if mode == "cal_strict" else ORIGINAL_HIGH, n, area)
        if mode == "cal_recall80":
            retrospective = points(marks, n, area, RETRO)
            _, alerts = track_alerts(rows, scenes, cut)
            change = turnover(raw_hits, alerts, scenes)
    fixed = {}
    for width in FIXED_WIDTHS:
        width_key = str(width)
        rows = tagged(0. if len(widths(arm)) == 1 else width)
        marks = rank_inputs(rows)
        cut = cutoff(lock["fixed_width_early_high"][width_key][arm])
        family = current_arm(arm)
        base_cut = cutoff(lock["fixed_width_early_high"][width_key][family])
        _, following = track_alerts(rows, scenes, base_cut)
        fixed[width_key] = dict(
            at_original_high=earlier_score.snapshot(marks, ORIGINAL_HIGH, n, area),
            at_july_high=earlier_score.snapshot(marks, cut, n, area),
            at_single_current_july_high=earlier_score.snapshot(marks, base_cut, n, area),
            turnover_vs_single_current_july_high=turnover(baseline_fixed[family][width_key], following, scenes),
            retrospective=points(marks, n, area, RETRO),
        )
    return dict(locked=locked, at_original=at_original, retrospective=retrospective, turnover=change, fixed=fixed)


def replay(data, project, lock_path, output):
    lock = audit.read(lock_path)
    assert lock["late_labels_before_lock"] is False and lock["formal_confirmation_scored"] is False
    old = audit.read(EDGE / "results.json")["scopes"]
    totals = {}
    for scope, (area, n) in SCOPES.items():
        scenes, day_rows, raw, detail = {}, {}, {}, {}
        for day in LATE:
            calls, penalties, coverage = bank(data, project, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(calls, truth, origin)
            scenes[day] = scene
            day_rows[day] = calls, penalties, two_dates(project, scene.positions)
            raw[day] = scene.mark(calls)
            detail[day] = dict(coverage=coverage, changes_by_original_high_role=change_by_role(raw[day], penalties))
        assert sum(len(scene.ship_ids) for scene in scenes.values()) == n
        _, raw_hits = track_alerts(raw, scenes, ORIGINAL_HIGH)
        fixed_base_hits = {}
        for arm in ("base_current", "catalogue_base_current"):
            fixed_base_hits[arm] = {}
            for width in FIXED_WIDTHS:
                cut = cutoff(lock["fixed_width_early_high"][str(width)][arm])
                rows = marked_arm(scenes, day_rows, arm, width)
                _, fixed_base_hits[arm][str(width)] = track_alerts(rows, scenes, cut)
        methods = {arm: evaluate_arm(arm, lock, scenes, day_rows, raw_hits, fixed_base_hits, n, area) for arm in ARMS}
        for arm, earlier in LEGACY.items():
            before = old[scope]["methods"][earlier]
            for k in ("locked", "at_original", "retrospective", "turnover"):
                assert methods[arm][k] == before[k], (scope, arm, k)
            fixed = methods[arm]["fixed"]["1.0"]
            for k, older in (("at_original_high", "width1_original_high"), ("at_july_high", "width1_july_high"),
                             ("retrospective", "width1_retrospective")):
                assert fixed[k] == before[older], (scope, arm, k)
        totals[scope] = dict(area_km2=area, ship_references=n, extra_budget=int(area // 1000),
                             by_day=detail, methods=methods)
    digest = sha256(audit.ordinary(lock_path).read_bytes()).hexdigest()
    save(output, dict(july_lock_sha256=digest, candidate_pool_unchanged=True,
                      formal_confirmation_scored=False, scopes=totals))


def verify(data, project):
    with TemporaryDirectory(prefix="rd_prejuly_sites_") as temp:
        lock, result = (Path(temp) / filename for filename in ("lock.json", "results.json"))
        calibrate(data, project, lock)
        lock_bytes = lock.read_bytes()
        assert lock_bytes == audit.ordinary(HERE / lock.name).read_bytes()
        replay(data, project, lock, result)
        result_bytes = result.read_bytes()
        assert result_bytes == audit.ordinary(HERE / result.name).read_bytes()
        digest = {lock.name: sha256(lock_bytes).hexdigest(), result.name: sha256(result_bytes).hexdigest()}
    save(HERE / "verification.json", dict(byte_identical_calibration_and_replay=True, sha256=digest,
                                          reproduced_prior_single_date_workpoints=True,
                                          formal_confirmation_scored=False))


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
