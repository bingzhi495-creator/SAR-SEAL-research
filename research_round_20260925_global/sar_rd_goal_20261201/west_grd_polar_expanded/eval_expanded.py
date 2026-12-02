"""Freeze July operation, then replay May-expanded training on development dates."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
POLAR = HERE.parent / "west_grd_polar_contrast"
sys.path.insert(0, str(POLAR))
from study_polar import (
    EARLY, EXPECTED_TRAIN_AND_LOCK, FIXED_WIDTHS, GRID, LATE, MODES, ORIGINAL_HIGH, RETRO,
    SCOPES, STRICT, adjust, audit, choose, earlier_score, original, points, rank_inputs,
    reference_pairs, references, save, scene_for, sphere, track_alerts, turnover, two_dates,
)
from train_expanded import ARMS as HEADS, fit, open_bank, scores

BASELINES = ("original", "catalogue", "single_vh_weak", "catalogue_single_vh_weak")
ACTIVE = ("single_vh_weak", *HEADS)
ARMS = ("original", "catalogue", *ACTIVE, *("catalogue_" + arm for arm in ACTIVE))


def widths(arm):
    return (0.,) if arm in ("original", "catalogue") else GRID


def coverage(bank):
    high = bank.calls[:, 0] >= ORIGINAL_HIGH
    return dict(candidates=len(bank.calls), single_vh=int(bank.solo.sum()), paired=int(bank.ready.sum()),
                above_original_high=int(high.sum()), single_vh_high=int((high & bank.solo).sum()),
                paired_high=int((high & bank.ready).sum()))


def checked_scores(bank, models):
    score = scores(bank, models)
    assert set(score) == {"original", *ACTIVE}
    shape = (len(bank.calls),)
    assert all(x.shape == shape and np.all((x >= 0.) & (x <= 1.)) for x in score.values())
    assert np.all(score["original"] == 0.) and np.all(score["single_vh_weak"][~bank.solo] == 0.)
    for arm in HEADS:
        np.testing.assert_array_equal(score[arm][~bank.ready], score["single_vh_weak"][~bank.ready])
    return score


def counts(point):
    if point is not None:
        return dict(tp=point["tp"], fp=point["fp"], threshold=point["threshold"])
    return None


def older_calibration(locked, previous):
    comparisons = {}
    for new, old in (("july_aligned", "aligned"), ("catalogue_july_aligned", "catalogue_aligned")):
        comparisons[new] = {mode: dict(
            expanded_width=locked[new][mode]["strength"], earlier_width=previous[old][mode]["strength"],
            expanded_point=counts(locked[new][mode]["point"]), earlier_point=counts(previous[old][mode]["point"]),
        ) for mode in MODES}
    return comparisons


def calibrate(data, project, output):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    models, training = fit(data, project)
    n, area = EXPECTED_TRAIN_AND_LOCK
    table = {name: {w: {} for w in widths(name)} for name in ARMS}
    by_day = {}
    for day in EARLY:
        bank = open_bank(data, project, day, "full")
        truth, grid = references(project, data, day)
        xyz = sphere(bank.calls, grid)
        location = dict(zip(map(tuple, bank.calls[:, 1:]), xyz, strict=True))
        observed, catalogue = checked_scores(bank, models), two_dates(project, xyz)
        by_day[day] = dict(roles=dict(Counter(role for role, _ in truth)), coverage=coverage(bank))
        for name, options in table.items():
            for strength in options:
                proposals = adjust(bank.calls, observed, catalogue, name, strength)
                marked, merged = mark_scene(truth, [(float(z), location[r, c], 0) for z, r, c in proposals])
                assert merged == 0 and len(marked) == len(proposals)
                options[strength][day] = marked
    assert sum(x["roles"]["ship"] for x in by_day.values()) == n
    trials = {arm: [dict(strength=w, **points(daily, n, area, MODES)) for w, daily in options.items()]
              for arm, options in table.items()}
    locked = {arm: {mode: choose(trial, mode) for mode in MODES} for arm, trial in trials.items()}
    fixed = {str(w): {arm: next(t["cal_recall80"] for t in options if t["strength"] == (
        0. if len(options) == 1 else w)) for arm, options in trials.items()} for w in FIXED_WIDTHS}
    previous = audit.read(POLAR / "lock.json")
    assert all(locked[name] == previous["locked"][name] for name in BASELINES)
    assert all(fixed[w][name] == previous["fixed_width_early_high"][w][name]
               for w in fixed for name in BASELINES)
    save(output, dict(area_km2=area, ship_references=n, training=training, july=by_day, trials=trials,
                      locked=locked, fixed_width_early_high=fixed,
                      comparison_with_earlier_july_aligned=older_calibration(locked, previous["locked"]),
                      late_labels_before_lock=False, formal_confirmation_scored=False))


def late_points(collection, cutoff, ships, area):
    return earlier_score.snapshot(rank_inputs(collection), cutoff, ships, area)


def evaluate_arm(name, lock, scenes, day_rows, baseline_hits, ships, area):
    cache = {}

    def tagged(w):
        if w not in cache:
            cache[w] = {day: scenes[day].mark(adjust(calls, p, h, name, w))
                        for day, (calls, p, h) in day_rows.items()}
        return cache[w]

    deployed, original_cut = {}, {}
    for mode, item in lock["locked"][name].items():
        chosen = item["point"]
        threshold = None if chosen is None else chosen["threshold"]
        collection = tagged(item["strength"])
        deployed[mode] = late_points(collection, threshold, ships, area)
        original_cut[mode] = late_points(collection, STRICT if mode == "cal_strict" else ORIGINAL_HIGH, ships, area)
        if mode == "cal_recall80":
            retrospective = points(rank_inputs(collection), ships, area, RETRO)
            _, hits = track_alerts(collection, scenes, threshold)
            alert_change = turnover(baseline_hits, hits, scenes)
    fixed = {}
    for width in FIXED_WIDTHS:
        at_width = tagged(0. if len(widths(name)) == 1 else width)
        july = lock["fixed_width_early_high"][str(width)][name]
        threshold = None if july is None else july["threshold"]
        fixed[str(width)] = dict(at_original_high=late_points(at_width, ORIGINAL_HIGH, ships, area),
                                 at_july_high=late_points(at_width, threshold, ships, area),
                                 retrospective=points(rank_inputs(at_width), ships, area, RETRO))
    return dict(locked=deployed, by_original_cut=original_cut, retrospective=retrospective,
                turnover=alert_change, fixed=fixed)


def older_replay(methods, previous):
    comparisons = {}
    for new, old in (("july_aligned", "aligned"), ("catalogue_july_aligned", "catalogue_aligned")):
        def readings(row):
            return dict(july_high=counts(row["locked"]["cal_recall80"]),
                        same_recall80=counts(row["retrospective"]["cal_recall80"]),
                        fixed_same_recall80={width: counts(trace["retrospective"]["cal_recall80"])
                                             for width, trace in row["fixed"].items()})
        comparisons[new] = dict(expanded=readings(methods[new]), earlier=readings(previous[old]))
    return comparisons


def replay(data, project, lock_file, output):
    lock = audit.read(lock_file)
    assert lock["late_labels_before_lock"] is False and lock["formal_confirmation_scored"] is False
    models, training = fit(data, project)
    assert training == lock["training"]
    previous = audit.read(POLAR / "results.json")["scopes"]
    out = {}
    for scope, (area, ships) in SCOPES.items():
        day_rows, scenes, before, detail = {}, {}, {}, {}
        for day in LATE:
            bank = open_bank(data, project, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(bank.calls, truth, origin)
            score = checked_scores(bank, models)
            day_rows[day] = bank.calls, score, two_dates(project, scene.positions)
            scenes[day] = scene
            before[day] = scene.mark(bank.calls)
            detail[day] = dict(coverage=coverage(bank), label_pairs=reference_pairs(bank, truth, origin, score))
        assert sum(len(scene.ship_ids) for scene in scenes.values()) == ships
        _, baseline_hits = track_alerts(before, scenes, ORIGINAL_HIGH)
        results = {arm: evaluate_arm(arm, lock, scenes, day_rows, baseline_hits, ships, area) for arm in ARMS}
        earlier = previous[scope]["methods"]
        assert all(results[name] == earlier[name] for name in BASELINES)
        out[scope] = dict(ship_references=ships, area_km2=area, extra_budget=int(area // 1000),
                          by_day=detail, methods=results,
                          comparison_with_earlier_july_aligned=older_replay(results, earlier))
    save(output, dict(july_lock_sha256=sha256(audit.ordinary(lock_file).read_bytes()).hexdigest(),
                      fixed_same_current_geometry=True, formal_confirmation_scored=False, scopes=out))


def verify(data, project):
    with TemporaryDirectory(prefix="rd_grd_polar_expanded_") as folder:
        fresh_lock, fresh_results = (Path(folder) / name for name in ("lock.json", "results.json"))
        calibrate(data, project, fresh_lock)
        lock_bytes = fresh_lock.read_bytes()
        assert lock_bytes == audit.ordinary(HERE / fresh_lock.name).read_bytes()
        replay(data, project, fresh_lock, fresh_results)
        result_bytes = fresh_results.read_bytes()
        assert result_bytes == audit.ordinary(HERE / fresh_results.name).read_bytes()
        digests = {fresh_lock.name: sha256(lock_bytes).hexdigest(),
                   fresh_results.name: sha256(result_bytes).hexdigest()}
    save(HERE / "verification.json", dict(byte_identical_refitting_and_replay=True,
                                          reproduced_prior_baselines=True,
                                          formal_confirmation_scored=False, verified_sha256=digests))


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
