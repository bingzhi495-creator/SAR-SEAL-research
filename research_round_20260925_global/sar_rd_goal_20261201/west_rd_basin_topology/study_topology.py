"""Freeze early topology controls and score only the two retained late development dates."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import check_grad, minimize
from sklearn.metrics import roc_auc_score

from topology import BRANCHES, FEATURES

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_paired_identity_distill"))
from student import labelled
from models import Head, MAX_ITERATIONS, RIDGE, loss
from study import EXPECTED_TRAIN_AND_LOCK, RAW, SCOPES, STRICT, audit, changed, earlier_score, original
from study import references, scene_for, sphere, track_alerts, turnover

EARLY = ("20200719", "20200724")
LATE = ("20200824", "20200910")
TRAIN_DAY = "20200724"
ARMS = ("original", "zero_slot", *BRANCHES)
MODES = ("cal_strict", "cal_recall80")
RETRO = ("cal_recall80", "area", "area_precision90")
WIDTHS = (0., .25, .5, 1., 2.)
FIXED = (.5, 1.)
ROLE_MASS = np.array([.2, .4, .4])


def save(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_bank(data, day, scope):
    root = audit.ordinary(data / HERE.name / f"{day}_{scope}_topology.npz")
    with np.load(root, allow_pickle=False) as bank:
        calls, ready, coverage, values = (bank[name] for name in ("calls", "ready", "coverage", "values"))
    if scope != "train":
        expected = original(data, day, "sub" if scope == "sub" else "full")
    else:
        with np.load(audit.ordinary(data / "peak_aligned_identity" / f"{day}_blind.npz"),
                     allow_pickle=False) as bank:
            expected = bank["calls"]
    np.testing.assert_array_equal(calls, expected)
    assert ready.dtype == bool and values.shape == (len(calls), len(BRANCHES), len(FEATURES))
    np.testing.assert_array_equal(ready, coverage >= .60)
    assert np.isfinite(values[ready]).all() and np.isnan(values[~ready]).all()
    return calls, ready, coverage, values


def design(bank, ids, arm):
    calls, _, covered, features = bank
    if arm == "zero_slot":
        topology = np.zeros((len(calls[ids]), len(FEATURES)))
    else:
        topology = features[ids, BRANCHES.index(arm)]
    return np.column_stack((calls[ids, 0], covered[ids], topology))


def fit(data, project):
    bank = read_bank(data, TRAIN_DAY, "train")
    ids, roles, selection = labelled(data, project, TRAIN_DAY, bank[0])
    available = bank[1][ids]
    ids, roles = ids[available], roles[available]
    counts = np.bincount(roles, minlength=3)
    assert (counts > 0).all()
    sample_weight = ROLE_MASS[roles] / counts[roles]
    np.testing.assert_allclose(np.bincount(roles, weights=sample_weight), ROLE_MASS, atol=1e-12, rtol=0)
    models, note = {}, {}
    for name in ARMS[1:]:
        x = design(bank, ids, name)
        mean, scale = x.mean(axis=0), x.std(axis=0)
        used = scale > 1e-9
        scale[~used] = 1.
        matrix = np.column_stack((np.ones(len(x)), (x - mean) / scale))
        init = np.zeros(2 * matrix.shape[1])
        objective = lambda w: loss(w, matrix, roles, sample_weight, "factor")
        probe = np.linspace(-.05, .05, len(init))
        gradient = check_grad(lambda w: objective(w)[0], lambda w: objective(w)[1], probe)
        fitted = minimize(objective, init, jac=True, method="L-BFGS-B",
                          options=dict(maxiter=MAX_ITERATIONS, ftol=1e-13, gtol=5e-9))
        assert gradient < 1e-6 and fitted.success and fitted.fun < objective(init)[0]
        model = Head("factor", name, mean, scale, fitted.x.reshape(-1, 2))
        _, present, identity = model.apply(x)
        known = roles > 0
        models[name] = model
        note[name] = dict(valid_training_dimensions=int(used.sum()), coefficient_slots=len(init),
                          optimized_steps=int(fitted.nit), gradient_error=float(gradient),
                          final_loss=float(fitted.fun),
                          fit_object_auc=float(roc_auc_score(known, present)),
                          fit_identity_auc=float(roc_auc_score(roles[known] == 2, identity[known])))
    return models, dict(day=TRAIN_DAY, selection=selection, common_training_roles=counts.tolist(),
                        role_mass=ROLE_MASS.tolist(), ridge=RIDGE, iteration_limit=MAX_ITERATIONS, arms=note)


def scores(bank, models):
    calls, available, _, _ = bank
    out = {"original": np.zeros(len(calls))}
    for name, model in models.items():
        correction = np.zeros(len(calls))
        if available.any():
            vessel, _, _ = model.apply(design(bank, available, name))
            correction[available] = 1. - vessel
        assert np.all((correction >= 0.) & (correction <= 1.))
        out[name] = correction
    return out


def widths(arm):
    return (0.,) if arm == "original" else WIDTHS


def points(rows, n, area, modes):
    cuts = earlier_score.summarize(rows, n, area)
    return {k: earlier_score.snapshot(rows, cuts[k], n, area) for k in modes}


def pick(table, mode):
    available = [r for r in table if r[mode] is not None]
    if not available:
        return {"width": 0., "point": None}
    def quality(item):
        result = item[mode]
        return ((-result["tp"], result["fp"]) if mode == "cal_strict"
                else (result["fp"], -result["tp"])) + (item["width"],)
    row = min(available, key=quality)
    return {"width": row["width"], "point": row[mode]}


def coverage(bank):
    calls, ready, _, _ = bank
    high = calls[:, 0] >= RAW
    return dict(candidates=len(ready), ready=int(ready.sum()), original_high=int(high.sum()),
                ready_at_original_high=int((ready & high).sum()))


def calibrate(data, project, output):
    models, training = fit(data, project)
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    ships, area = EXPECTED_TRAIN_AND_LOCK
    levels = {arm: {w: {} for w in widths(arm)} for arm in ARMS}
    domains = {}
    for day in EARLY:
        refs, grid = references(project, data, day)
        bank = read_bank(data, day, "cal")
        values = scores(bank, models)
        coords = sphere(bank[0], grid)
        domains[day] = dict(roles=dict(Counter(role for role, _ in refs)), coverage=coverage(bank))
        for arm in ARMS:
            for width, marks in levels[arm].items():
                corrected = changed(bank[0], values[arm], width)
                rows, merged = mark_scene(refs, [(float(score), p, 0) for score, p in zip(corrected[:, 0], coords)])
                assert merged == 0 and len(rows) == len(corrected)
                marks[day] = rows
    assert sum(r["roles"]["ship"] for r in domains.values()) == ships
    table = {arm: [dict(width=w, **points(rows, ships, area, MODES))
                   for w, rows in vals.items()] for arm, vals in levels.items()}
    locked = {arm: {mode: pick(entries, mode) for mode in MODES} for arm, entries in table.items()}
    expected = audit.read(PUBLIC / "dense_polar_channels/calibration.json")["aligned"]["locked"]
    for mode, row in locked["original"].items():
        assert row["point"]["threshold"] == expected[mode]["threshold"]
        assert row["point"]["breakdown"] == expected[mode]["breakdown"]
    fixed = {str(w): {arm: next(t["cal_recall80"] for t in options if t["width"] == (
        0. if len(options) == 1 else w)) for arm, options in table.items()} for w in FIXED}
    save(output, dict(training=training, area_km2=area, ship_references=ships, domains=domains,
                      trials=table, locked=locked, fixed_width_early_high=fixed,
                      late_labels_before_lock=False, formal_confirmation_scored=False))


def rank(records):
    return {day: [(s, k) for s, k, _, _ in rows] for day, rows in records.items()}


def replay(data, project, lock_file, output):
    lock = audit.read(lock_file)
    assert not lock["late_labels_before_lock"] and not lock["formal_confirmation_scored"]
    models, training = fit(data, project)
    assert training == lock["training"]
    result = {}
    for scope, (area, ships) in SCOPES.items():
        scenes, day_rows, before, detail = {}, {}, {}, {}
        for day in LATE:
            bank = read_bank(data, day, scope)
            origin = audit.origin(data, day, original(data, day, "full"))
            truth = audit.references(project, data, day, origin)[scope]
            scene = scene_for(bank[0], truth, origin)
            scenes[day], day_rows[day] = scene, (bank[0], scores(bank, models))
            before[day] = scene.mark(bank[0])
            detail[day] = coverage(bank)
        assert sum(len(scene.ship_ids) for scene in scenes.values()) == ships
        _, base_hits = track_alerts(before, scenes, RAW)
        arms = {}
        for arm in ARMS:
            cached = {}

            def query(width):
                if width not in cached:
                    cached[width] = {day: scenes[day].mark(changed(calls, weight[arm], width))
                                     for day, (calls, weight) in day_rows.items()}
                return cached[width]

            locked, original_points = {}, {}
            for mode, picked in lock["locked"][arm].items():
                records = query(picked["width"])
                marks = rank(records)
                p = picked["point"]
                threshold = None if p is None else p["threshold"]
                locked[mode] = earlier_score.snapshot(marks, threshold, ships, area)
                original_points[mode] = earlier_score.snapshot(
                    marks, RAW if mode == "cal_recall80" else STRICT, ships, area)
                if mode == "cal_recall80":
                    retro = points(marks, ships, area, RETRO)
                    _, found = track_alerts(records, scenes, threshold)
                    change = turnover(base_hits, found, scenes)
            same = {}
            for width in FIXED:
                marks = rank(query(0. if arm == "original" else width))
                locked_point = lock["fixed_width_early_high"][str(width)][arm]
                same[str(width)] = dict(at_original_high=earlier_score.snapshot(marks, RAW, ships, area),
                                        at_july_high=earlier_score.snapshot(marks, locked_point["threshold"], ships, area),
                                        retrospective=points(marks, ships, area, RETRO))
            arms[arm] = dict(locked=locked, at_original_cut=original_points, retrospective=retro,
                             turnover=change, fixed=same)
        original_summary = arms["original"]["locked"]["cal_recall80"]
        base = (original_summary["tp"], original_summary["fp"])
        assert base == {"full": (136, 631), "sub": (27, 59)}[scope]
        result[scope] = dict(ships=ships, area_km2=area, extra_budget=int(area//1000),
                             coverage_by_day=detail, methods=arms)
    digest = sha256(audit.ordinary(lock_file).read_bytes()).hexdigest()
    save(output, dict(july_lock_sha256=digest, formal_confirmation_scored=False, scopes=result))


def verify(data, project):
    with TemporaryDirectory(prefix="rd_basin_qc_") as directory:
        directory = Path(directory)
        lock, results = directory / "lock.json", directory / "results.json"
        calibrate(data, project, lock)
        replay(data, project, lock, results)
        digests = {}
        for changed_output in (lock, results):
            expected = HERE / changed_output.name
            assert changed_output.read_bytes() == expected.read_bytes()
            digests[expected.name] = sha256(expected.read_bytes()).hexdigest()
    save(HERE / "verification.json", dict(byte_identical_refit_and_replay=True,
                                          formal_confirmation_scored=False, sha256=digests))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "replay", "verify"))
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    if args.stage == "calibrate":
        calibrate(args.data, args.project, HERE / "lock.json")
    elif args.stage == "replay":
        replay(args.data, args.project, HERE / "lock.json", HERE / "results.json")
    else:
        verify(args.data, args.project)
