"""Freeze July thresholds for registered GRD change before historical development scoring."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from manifest import HERE, LATE, PUBLIC
from measure import ORIGINAL_HIGH, READ_FLOOR
from source_candidates import original
sys.path.insert(0, str(PUBLIC / "west_object_identity_factorization"))
from inputs import EARLY, references, sphere
from study import EXPECTED_TRAIN_AND_LOCK, SCOPES, STRICT, audit, changed, earlier_score
from study import save, scene_for, track_alerts, turnover
sys.path.insert(0, str(PUBLIC / "west_facility_conditional"))
from history import two_dates
from experiment import choose

MODES = ("cal_strict", "cal_recall80")
RETRO = ("cal_recall80", "area", "area_precision90")
WIDTHS = (0., .25, .5, 1., 2.)
FIXED = 1.
ARMS = ("original", "catalogue", "weak_current", "history_global", "history_aligned", "history_mirror",
        "change_aligned", "change_mirror", "catalogue_change")


def scale_persistence(contrast):
    return np.clip((contrast - 8.) / 8., 0., 1.)


def reform(data, day, scope):
    cache = audit.ordinary(data / HERE.name / f"{day}_change.npz")
    with np.load(cache, allow_pickle=False) as row:
        calls, ready = (row[f"{scope}_{name}"] for name in ("calls", "ready"))
        values = {k: row[f"{scope}_{k}"] for k in ("current_strength", "past_global_persistence",
                                                   "past_persistence", "past_persistence_mirror",
                                                   "novelty", "novelty_mirror", "mirror_separation_m")}
    np.testing.assert_array_equal(calls, original(data, day, scope))
    assert ready.shape == (len(calls),) and ready.dtype == bool
    assert np.all(calls[ready, 0] >= READ_FLOOR)
    assert all(np.isfinite(x[ready]).all() and np.isnan(x[~ready]).all() for x in values.values())
    orig = np.zeros(len(calls))
    p = {"original": orig, "catalogue": orig}
    small = lambda v: np.where(ready, v, 0.)
    p["weak_current"] = small(np.clip((8. - values["current_strength"]) / 8., 0., 1.))
    p["history_global"] = small(scale_persistence(values["past_global_persistence"]))
    for kind in ("aligned", "mirror"):
        suffix = "" if kind == "aligned" else "_mirror"
        h = small(scale_persistence(values["past_persistence" + suffix]))
        novelty = small(np.clip(values["novelty" + suffix] / 6., 0., 1.))
        p["history_" + kind] = h
        p["change_" + kind] = h * (1. - novelty)
    p["catalogue_change"] = p["change_aligned"]
    assert all(np.all((v >= 0.) & (v <= 1.)) and np.all(v[~ready] == 0.) for v in p.values())
    close = values["mirror_separation_m"] >= 80.
    cover = dict(picked=int((calls[:, 0] >= READ_FLOOR).sum()), ready=int(ready.sum()),
                 distinct_mirror_ready=int(close.sum()), nonoverlapping_lookup_ready=int((values["mirror_separation_m"] > 120.).sum()),
                 ready_at_original_high=int((ready & (calls[:, 0] >= ORIGINAL_HIGH)).sum()))
    return calls, ready, values, p, cover


def widths(arm):
    return (0.,) if arm in ("original", "catalogue") else WIDTHS


def adjusted(calls, hist, penalty, arm, width):
    rows = changed(calls, penalty, width)
    return rows[~hist] if arm in ("catalogue", "catalogue_change") else rows


def points(marks, ships, area, modes):
    thresholds = earlier_score.summarize(marks, ships, area)
    return {m: earlier_score.snapshot(marks, thresholds[m], ships, area) for m in modes}


def calibrate(data, project, output):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    ships, area = EXPECTED_TRAIN_AND_LOCK
    rows = {arm: {w: {} for w in widths(arm)} for arm in ARMS}
    coverage = {}
    for day in EARLY:
        calls, ready, _, scores, info = reform(data, day, "full")
        truth, grid = references(project, data, day)
        xyz = sphere(calls, grid)
        loc = dict(zip(map(tuple, calls[:, 1:]), xyz, strict=True))
        hist = two_dates(project, xyz)
        coverage[day] = dict(counts=dict(Counter(k for k, _ in truth)), history_catalogue=int(hist.sum()), **info)
        for arm in ARMS:
            for w in widths(arm):
                new = adjusted(calls, hist, scores[arm], arm, w)
                marks, merged = mark_scene(truth, [(float(s), loc[r, c], 0) for s, r, c in new])
                assert merged == 0 and len(marks) == len(new)
                rows[arm][w][day] = marks
    assert sum(x["counts"]["ship"] for x in coverage.values()) == ships
    trials = {arm: [dict(strength=w, **points(rows[arm][w], ships, area, MODES)) for w in widths(arm)]
              for arm in ARMS}
    selected = {arm: {mode: choose(attempts, mode) for mode in MODES} for arm, attempts in trials.items()}
    official = audit.read(PUBLIC / "dense_polar_channels/calibration.json")["aligned"]["locked"]
    for mode in MODES:
        for key in ("threshold", "breakdown"):
            assert selected["original"][mode]["point"][key] == official[mode][key]
    equal = {arm: next(a["cal_recall80"] for a in trials[arm] if a["strength"] == fixed_width(arm))
             for arm in ARMS}
    save(output, dict(reference_ships=ships, area_km2=area, coverage=coverage, selected=selected,
                      universal_width=FIXED, batch_at_universal_width=equal, trials=trials,
                      late_labels_before_lock=False, formal_confirmation_scored=False))


def fixed_width(arm):
    return 0. if arm in ("original", "catalogue") else FIXED


def rank_inputs(rows):
    return {day: [item[:2] for item in collection] for day, collection in rows.items()}


def contrast_by_role(observations, ready, fields):
    groups = {}
    for z, role, _, i in observations:
        if z < ORIGINAL_HIGH:
            break
        if role not in groups:
            groups[role] = Counter()
        row = groups[role]
        row["total"] += 1
        if not ready[i]:
            continue
        row["three_pass"] += 1
        row["offset_at_least_80m"] += int(fields["mirror_separation_m"][i] >= 80.)
        row["disjoint_60m_lookups"] += int(fields["mirror_separation_m"][i] > 120.)
        row["aligned_past_gt8"] += int(fields["past_persistence"][i] > 8.)
        row["mirror_past_gt8"] += int(fields["past_persistence_mirror"][i] > 8.)
        row["aligned_past_gt8_and_novelty_gt6"] += int(fields["past_persistence"][i] > 8. and fields["novelty"][i] > 6.)
        row["mirror_past_gt8_and_novelty_gt6"] += int(fields["past_persistence_mirror"][i] > 8. and fields["novelty_mirror"][i] > 6.)
    return {key: dict(v) for key, v in groups.items()}


def replay(data, project, lock_path, output):
    frozen = audit.read(lock_path)
    assert not frozen["late_labels_before_lock"] and not frozen["formal_confirmation_scored"]
    result = {}
    for scope, (area, ships) in SCOPES.items():
        scenes, inputs, observations, detail = {}, {}, {}, {}
        for day in LATE:
            calls, ready, fields, scores, notes = reform(data, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(calls, truth, origin)
            scenes[day] = scene
            hist = two_dates(project, scene.positions)
            inputs[day] = calls, scores, hist
            current = scene.mark(calls)
            observations[day] = current
            detail[day] = dict(coverage=notes, history_catalogue=int(hist.sum()),
                               contrasts_at_original_high=contrast_by_role(current, ready, fields))
        assert sum(len(s.ship_ids) for s in scenes.values()) == ships
        _, before = track_alerts(observations, scenes, ORIGINAL_HIGH)
        outs = {}
        for arm in ARMS:
            cache = {}

            def marked(w):
                if w not in cache:
                    cache[w] = {day: scenes[day].mark(adjusted(calls, h, ps[arm], arm, w))
                                for day, (calls, ps, h) in inputs.items()}
                return cache[w]

            at_lock, same, historical, gains = {}, {}, None, None
            for mode, picked in frozen["selected"][arm].items():
                collection = marked(picked["strength"])
                rows = rank_inputs(collection)
                pt = picked["point"]
                cutoff = None if pt is None else pt["threshold"]
                at_lock[mode] = earlier_score.snapshot(rows, cutoff, ships, area)
                orig = STRICT if mode == "cal_strict" else ORIGINAL_HIGH
                same[mode] = earlier_score.snapshot(rows, orig, ships, area)
                if mode == "cal_recall80":
                    _, selected = track_alerts(collection, scenes, cutoff)
                    gains = turnover(before, selected, scenes)
                    historical = points(rows, ships, area, RETRO)
            common = rank_inputs(marked(fixed_width(arm)))
            fixed_pt = frozen["batch_at_universal_width"][arm]
            cutoff = None if fixed_pt is None else fixed_pt["threshold"]
            outs[arm] = dict(locked=at_lock, at_original_cut=same, retrospective=historical, turnover=gains,
                             width_one_at_original_high=earlier_score.snapshot(common, ORIGINAL_HIGH, ships, area),
                             width_one_at_july_high=earlier_score.snapshot(common, cutoff, ships, area),
                             width_one_retrospective=points(common, ships, area, RETRO))
        baseline = audit.read(PUBLIC / "west_native_window_transfer/results.json")["scopes"][scope]["methods"]["original"]
        assert all(outs["original"]["locked"][m] == baseline["locked"][m] for m in MODES)
        result[scope] = dict(reference_ships=ships, area_km2=area, budget=int(area // 1000), per_day=detail, methods=outs)
    save(output, dict(july_lock_sha256=sha256(audit.ordinary(lock_path).read_bytes()).hexdigest(),
                      formal_confirmation_scored=False, scopes=result))


def verify(data, project):
    with TemporaryDirectory(prefix="rd_grd_change_check_") as path:
        a, b = (Path(path) / s for s in ("lock.json", "results.json"))
        calibrate(data, project, a)
        replay(data, project, a, b)
        hashes = {}
        for v in (a, b):
            assert v.read_bytes() == (HERE / v.name).read_bytes()
            hashes[v.name] = sha256(v.read_bytes()).hexdigest()
    save(HERE / "verification.json", dict(identical_refit_and_replay=True, sha256=hashes))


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

