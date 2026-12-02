"""Lock July polar scoring before scoring the two historical development acquisitions."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linear_sum_assignment

from heads import ARMS as HEADS, HERE, PUBLIC, fit, open_bank, scores
from extract_polar import EDGE, LATE, ORIGINAL_HIGH
from study_edge import (EARLY, EXPECTED_TRAIN_AND_LOCK, GRID, MODES, RETRO, SCOPES, STRICT, adjust,
                        audit, changed, choose, earlier_score, original, points, rank_inputs, references,
                        save, scene_for, sphere, track_alerts, turnover, two_dates)
sys.path.insert(0, str(PUBLIC))
from focused_teacher_hard_pairs.study import exclusive, ranking

ACTIVE = ("single_vh_weak", *HEADS)
ARMS = ("original", "catalogue", *ACTIVE, *("catalogue_" + arm for arm in ACTIVE))
FIXED_WIDTHS = (.5, 1.)


def widths(arm):
    return (0.,) if arm in ("original", "catalogue") else GRID


def coverage(bank):
    above = bank.calls[:, 0] >= ORIGINAL_HIGH
    v = bank.diagnostics[:, 0]
    return dict(candidates=len(bank.calls), single_vh=int(bank.solo.sum()), paired=int(bank.ready.sum()),
                above_original_high=int(above.sum()), single_vh_high=int((bank.solo & above).sum()),
                paired_high=int((bank.ready & above).sum()), calibrated_center=int(bank.center_ready.sum()),
                calibrated_center_high=int((bank.center_ready & above).sum()), vh_peak_reflect_gt120m=int((bank.ready & (v > 120.)).sum()))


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
        observed, catalogue = scores(bank, models), two_dates(project, xyz)
        by_day[day] = dict(roles=dict(Counter(role for role, _ in truth)), coverage=coverage(bank))
        for name, options in table.items():
            for strength in options:
                proposals = adjust(bank.calls, observed, catalogue, name, strength)
                vals, merged = mark_scene(truth, [(float(z), location[r, c], 0) for z, r, c in proposals])
                assert not merged and len(vals) == len(proposals)
                options[strength][day] = vals
    assert sum(x["roles"]["ship"] for x in by_day.values()) == n
    tries = {a: [dict(strength=w, **points(v, n, area, MODES)) for w, v in b.items()] for a, b in table.items()}
    locked = {a: {mode: choose(v, mode) for mode in MODES} for a, v in tries.items()}
    equal = {str(w): {a: next(x["cal_recall80"] for x in v if x["strength"] == (
        0. if len(v) == 1 else w)) for a, v in tries.items()} for w in FIXED_WIDTHS}
    previous = audit.read(EDGE / "lock.json")["locked"]
    for new, old in (("original", "original"), ("catalogue", "catalogue"), ("single_vh_weak", "halo_refresh"),
                     ("catalogue_single_vh_weak", "catalogue_halo_refresh")):
        assert locked[new] == previous[old]
    save(output, dict(area_km2=area, ship_references=n, training=training, july=by_day, trials=tries,
                      locked=locked, fixed_width_early_high=equal, late_labels_before_lock=False,
                      formal_confirmation_scored=False))


def near_pairs(bank, sole_rows, ship, match_vh, match_vv):
    eligible = bank.ready[sole_rows]
    pos = sole_rows[ship & eligible]
    neg = sole_rows[~ship & eligible]
    z = abs(bank.calls[pos, None, 0] - bank.calls[None, neg, 0])
    g = abs(bank.marginal[pos, None, 0] - bank.marginal[None, neg, 0])
    h = abs(bank.marginal[pos, None, 1] - bank.marginal[None, neg, 1])
    allowed = z <= .15
    weights = z.copy()
    if match_vh:
        allowed &= g <= 1.
        weights += .05 * g
    if match_vv:
        allowed &= h <= 1.
        weights += .05 * h
    if not allowed.any():
        return pos[:0], neg[:0]
    p, n = linear_sum_assignment(np.where(allowed, weights, (1. + weights.max()) * (min(len(pos), len(neg)) + 1)))
    keep = allowed[p, n]
    return pos[p[keep]], neg[n[keep]]


def reference_pairs(bank, truth, origin, corrected):
    rows, ship = exclusive(bank.calls, truth, origin)
    out = {}
    ranks = {arm: changed(bank.calls, weight, 1.)[:, 0] for arm, weight in corrected.items()}
    for name, vh, vv in (("rd_only", False, False), ("rd_and_vh", True, False), ("rd_vh_vv", True, True)):
        p, n = near_pairs(bank, rows, ship, vh, vv)
        out[name] = dict(pairs=len(p), scores={a: ranking(z, p, n) for a, z in ranks.items()},
                         both_vh_peaks_off_center_gt60m=int(np.sum((bank.diagnostics[p, 0] > 60.) &
                                                                (bank.diagnostics[n, 0] > 60.))))
    return out


def replay(data, project, lock_file, output):
    lock = audit.read(lock_file)
    assert not lock["late_labels_before_lock"] and not lock["formal_confirmation_scored"]
    models, training = fit(data, project)
    assert training == lock["training"]
    old_result = audit.read(EDGE / "results.json")["scopes"]
    out = {}
    for scope, (area, n) in SCOPES.items():
        day_rows, scenes, before, detail = {}, {}, {}, {}
        for day in LATE:
            bank = open_bank(data, project, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(bank.calls, truth, origin)
            s = scores(bank, models)
            day_rows[day] = bank.calls, s, two_dates(project, scene.positions)
            scenes[day] = scene
            before[day] = scene.mark(bank.calls)
            detail[day] = dict(coverage=coverage(bank), label_pairs=reference_pairs(bank, truth, origin, s))
        assert sum(len(s.ship_ids) for s in scenes.values()) == n
        _, first_hits = track_alerts(before, scenes, ORIGINAL_HIGH)
        results = {}
        for arm in ARMS:
            cache = {}

            def tagged(w):
                if w not in cache:
                    cache[w] = {day: scenes[day].mark(adjust(calls, p, h, arm, w))
                                for day, (calls, p, h) in day_rows.items()}
                return cache[w]

            deployed, by_old_cut, retro, rec = {}, {}, None, None
            for mode, item in lock["locked"][arm].items():
                v = tagged(item["strength"])
                valid = item["point"]
                threshold = None if valid is None else valid["threshold"]
                marks = rank_inputs(v)
                deployed[mode] = earlier_score.snapshot(marks, threshold, n, area)
                by_old_cut[mode] = earlier_score.snapshot(marks, STRICT if mode == "cal_strict" else ORIGINAL_HIGH, n, area)
                if mode == "cal_recall80":
                    retro = points(marks, n, area, RETRO)
                    _, hits = track_alerts(v, scenes, threshold)
                    rec = turnover(first_hits, hits, scenes)
            equal = {}
            for w in FIXED_WIDTHS:
                marks = rank_inputs(tagged(0. if len(widths(arm)) == 1 else w))
                chosen = lock["fixed_width_early_high"][str(w)][arm]
                threshold = None if chosen is None else chosen["threshold"]
                equal[str(w)] = dict(at_original_high=earlier_score.snapshot(marks, ORIGINAL_HIGH, n, area),
                                     at_july_high=earlier_score.snapshot(marks, threshold, n, area),
                                     retrospective=points(marks, n, area, RETRO))
            results[arm] = dict(locked=deployed, by_original_cut=by_old_cut, retrospective=retro, turnover=rec, fixed=equal)
        for new, old in (("original", "original"), ("catalogue", "catalogue"), ("single_vh_weak", "halo_refresh"),
                         ("catalogue_single_vh_weak", "catalogue_halo_refresh")):
            historic = old_result[scope]["methods"][old]
            assert results[new]["locked"] == historic["locked"]
            assert results[new]["retrospective"] == historic["retrospective"]
        out[scope] = dict(ship_references=n, area_km2=area, extra_budget=int(area // 1000), by_day=detail, methods=results)
    digest = sha256(audit.ordinary(lock_file).read_bytes()).hexdigest()
    save(output, dict(july_lock_sha256=digest, fixed_same_current_geometry=True,
                      formal_confirmation_scored=False, scopes=out))


def verify(data, project):
    with TemporaryDirectory(prefix="rd_grd_polar_replay_") as folder:
        a, b = (Path(folder) / k for k in ("lock.json", "results.json"))
        calibrate(data, project, a)
        replay(data, project, a, b)
        verified = {}
        for f in (a, b):
            raw = f.read_bytes()
            assert raw == (HERE / f.name).read_bytes()
            verified[f.name] = sha256(raw).hexdigest()
    save(HERE / "verification.json", dict(byte_identical_refitting_and_replay=True,
                                          reproduced_prior_full_halo_workpoint=True,
                                          formal_confirmation_scored=False, verified_sha256=verified))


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

