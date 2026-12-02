"""Train on July candidates, freeze thresholds, then replay historical acquisitions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import check_grad, minimize
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from scoring import AMPLITUDE, apply_penalty

PUBLIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PUBLIC / "west_object_identity_factorization"))
from inputs import EARLY, ROLES, TRAIN_DAY, audit, product_truth, references, sphere
from models import Head, MAX_ITERATIONS, RIDGE, loss
from study import EXPECTED_TRAIN_AND_LOCK, MODES, RAW, SCOPES, STRICT, changed, earlier_score
from study import fit as fit_prior
from study import inputs as prior_inputs
from study import original, save, scene_for, track_alerts, turnover
from west_native_window_transfer.bounds import CandidateBank, optimistic_bounds

ARMS = {"support_only": None, "native64": (0, 0), "native128": (1, 0), "shift128": (1, 1)}
FALLBACK_ARMS = {"factor_plus128": "native128", "factor_plus_support": "support_only"}
METHODS = ("original", *ARMS, "prior_factor", *FALLBACK_ARMS)
LABEL_WEIGHTS = np.array([.2, .4, .4])


def read_bank(data, day, scope):
    path = audit.ordinary(data / "west_native_window_transfer" / f"{day}_native.npz")
    with np.load(path, allow_pickle=False) as archive:
        calls, tensor, measured, nominal = (archive[f"{scope}_{name}"] for name in
                                            ("calls", "features", "measured", "nominal"))
    fixed = original(data, day, scope) if scope != "train" else None
    if fixed is None:
        parent = audit.ordinary(data / "west_disjoint_consensus_rank" / f"{day}_features.npz")
        with np.load(parent, allow_pickle=False) as archive:
            fixed = archive["train_calls"]
    np.testing.assert_array_equal(calls, fixed)
    assert tensor.shape == (len(calls), 3, 2, 4)
    assert measured.shape == nominal.shape == (len(calls), 3)
    assert measured.dtype == nominal.dtype == bool
    assert (nominal <= measured).all()
    assert (measured[:, 1:] <= measured[:, :-1]).all()
    assert np.isfinite(tensor[measured]).all()
    assert ((0 <= tensor[measured]) & (tensor[measured] <= 1.000001)).all()
    return calls, tensor, measured, nominal


def features(bank, arm, rows):
    calls, tensor, measured, nominal = bank
    channel = ARMS[arm]
    spectrum = np.zeros((len(calls), 4)) if channel is None else tensor[:, channel[0], channel[1]]
    return np.column_stack((calls[rows, 0], nominal[rows, 1], measured[rows, 2], spectrum[rows]))


def fit_heads(data, project):
    bank = read_bank(data, TRAIN_DAY, "train")
    calls, _, measured, _ = bank
    grid, reference_points, labels, admitted = product_truth(data, project, TRAIN_DAY)
    distances, neighbors = cKDTree(reference_points).query(sphere(calls, grid), k=2)
    unique = (distances[:, 0] <= 200.) & (distances[:, 1] > 200.)
    matching = {}
    for i in np.flatnonzero(unique):
        j = neighbors[i, 0]
        if admitted[j] and labels[j] > 0:
            matching.setdefault(j, i)
    known = np.asarray([i for i in matching.values() if measured[i, 1]])
    target = np.asarray([labels[j] for j, i in matching.items() if measured[i, 1]])
    tiles = calls[:, 1:].astype(int) // 512 * 512
    eligible = measured[:, 1] & (distances[:, 0] > 600.)
    weak = []
    for (row, col), n in sorted(Counter(map(tuple, tiles[known])).items()):
        pool = np.flatnonzero(eligible & np.all(tiles == [row, col], axis=1))
        rng = np.random.default_rng(np.random.SeedSequence([30533, int(row), int(col)]))
        weak.extend(rng.choice(pool, min(n, len(pool)), replace=False))
    rows, target = np.r_[known, np.asarray(weak, int)], np.r_[target, np.zeros(len(weak), int)]
    assert len(rows) == len(np.unique(rows)) and measured[rows, 1].all()
    counts = np.bincount(target)
    assert len(counts) == 3 and (counts > 0).all()
    sample_weight = LABEL_WEIGHTS[target] / counts[target]
    heads, receipts = {}, {}
    for arm in ARMS:
        x = features(bank, arm, rows)
        center, scale = x.mean(0), x.std(0)
        scale[scale <= 1e-10] = 1.
        design = np.column_stack((np.ones(len(x)), (x - center) / scale))

        def objective(w):
            return loss(w, design, target, sample_weight, "factor")

        initial = np.zeros(2 * design.shape[1])
        probe = np.linspace(-.05, .05, len(initial))
        numeric_error = check_grad(lambda w: objective(w)[0], lambda w: objective(w)[1], probe)
        optimum = minimize(objective, initial, jac=True, method="L-BFGS-B",
                           options=dict(maxiter=MAX_ITERATIONS, ftol=1e-13, gtol=5e-9))
        assert numeric_error < 1e-6 and optimum.success and optimum.fun < objective(initial)[0]
        head = Head("factor", arm, center, scale, optimum.x.reshape(-1, 2))
        _, _, identity = head.apply(x)
        yes = target > 0
        heads[arm] = head
        receipts[arm] = dict(parameters=len(initial), active_input_count=int(np.count_nonzero(x.std(0))),
                             optimization_steps=int(optimum.nit), objective_final=float(optimum.fun),
                             finite_difference_error=float(numeric_error),
                             ship_vs_nonship_train_auc=float(roc_auc_score(target[yes] == 2, identity[yes])))
    return heads, dict(day=TRAIN_DAY, available_128=int(measured[:, 1].sum()),
                       counts=dict(zip(ROLES, counts.tolist(), strict=True)),
                       counts_from_naturally_missing_256=dict(zip(
                           ROLES, np.bincount(target[~measured[rows, 2]], minlength=3).tolist(), strict=True)),
                       weak_minimum_distance=float(distances[weak, 0].min()), grid_verification=grid.verification,
                       weak_sampler=30533, l2=RIDGE, max_iterations=MAX_ITERATIONS, arms=receipts)


def predict(data, day, scope, heads, prior):
    bank = read_bank(data, day, scope)
    calls, _, measured, _ = bank
    _, original_long, prior_scores = prior_inputs(data, day, scope, prior)
    if day != EARLY[0]:
        np.testing.assert_array_equal(original_long, measured[:, 2])
    predictions = {"original": calls, "prior_factor": changed(calls, prior_scores["factor_observed"][0], AMPLITUDE)}
    ready = measured[:, 1]
    for arm in ARMS:
        scores = heads[arm].apply(features(bank, arm, ready))[0]
        predictions[arm] = apply_penalty(calls, ready, scores)
    replacement = ready & ~measured[:, 2]
    for new, arm in FALLBACK_ARMS.items():
        p = heads[arm].apply(features(bank, arm, replacement))[0]
        predictions[new] = apply_penalty(predictions["prior_factor"], replacement, p)
        np.testing.assert_array_equal(predictions[new][~replacement], predictions["prior_factor"][~replacement])
    return predictions, measured, original_long


def calibrate(data, project, output):
    sys.path.insert(0, str(project))
    from score_ground import mark_scene

    heads, training = fit_heads(data, project)
    prior, _ = fit_prior(data, project)
    n, area = EXPECTED_TRAIN_AND_LOCK
    marks = {arm: {} for arm in METHODS}
    support = {}
    ships = 0
    for day in EARLY:
        ref, grid = references(project, data, day)
        ships += sum(k == "ship" for k, _ in ref)
        candidates, measured, retained = predict(data, day, "full", heads, prior)
        support[day] = dict(count=len(measured), native_by_width=measured.sum(axis=0).tolist(),
                            prior_long_count=int(retained.sum()))
        location = sphere(candidates["original"], grid)
        for arm, calls in candidates.items():
            obs, merged = mark_scene(ref, [(float(score), pt, 0) for score, pt in zip(calls[:, 0], location, strict=True)])
            assert not merged and len(obs) == len(calls)
            marks[arm][day] = obs
    assert ships == n
    modes = {}
    conservative = {}
    for arm, rows in marks.items():
        selected = earlier_score.summarize(rows, n, area)
        strict = earlier_score.summarize(rows, n, area, conservative=True)
        modes[arm] = {m: earlier_score.snapshot(rows, selected[m], n, area) for m in MODES}
        conservative[arm] = {m: earlier_score.snapshot(rows, strict[m], n, area, conservative=True) for m in MODES}
    baseline = audit.read(PUBLIC / "dense_polar_channels/calibration.json")["aligned"]["locked"]
    for mode in MODES:
        for key in ("threshold", "breakdown"):
            assert modes["original"][mode][key] == baseline[mode][key]
    prior_expected = audit.read(PUBLIC / "west_object_identity_factorization/common_amplitude_lock.json")
    assert modes["prior_factor"] == prior_expected["thresholds"]["factor_observed"]
    save(output, dict(area_km2=area, known_ships=n, fit=training, support=support, working_points=modes,
                      conservative=conservative, max_penalty=AMPLITUDE, geographic_lock_reproduced=True,
                      official_confirmation_scored=False, late_reference_opened=False))


def partition(rows, mask, cut):
    return dict(Counter(kind for score, kind, _, i in rows
                        if (cut is not None and score >= cut and mask[i])))


def evaluate(data, project, lock_path, output):
    lock_bytes = audit.ordinary(lock_path).read_bytes()
    lock = json.loads(lock_bytes)
    assert lock["max_penalty"] == AMPLITUDE and not lock["late_reference_opened"]
    heads, training = fit_heads(data, project)
    assert training == lock["fit"]
    prior, _ = fit_prior(data, project)
    results = {}
    for scope, (area, ships) in SCOPES.items():
        marked = {arm: {} for arm in METHODS}
        scenes, coverage, windows = {}, {}, {}
        partial_banks = {arm: {} for arm in ("original", "prior_factor")}
        for day in audit.DAYS:
            origin = audit.origin(data, day, original(data, day, "full"))
            events = audit.references(project, data, day, origin)[scope]
            candidates, measured, retained = predict(data, day, scope, heads, prior)
            scene = scene_for(candidates["original"], events, origin)
            scenes[day] = scene
            windows[day] = {"missing256_measured128": measured[:, 1] & ~retained,
                            "no128": ~measured[:, 1], "native256": retained}
            coverage[day] = dict(candidates=len(measured), measured_by_width=measured.sum(axis=0).tolist(),
                                 missing256_with128=int(windows[day]["missing256_measured128"].sum()))
            for arm, calls in candidates.items():
                marked[arm][day] = scene.mark(calls)
                if arm in partial_banks:
                    partial_banks[arm][day] = CandidateBank(calls[:, 0], ~retained, scene.neighbors, len(events))
        assert sum(len(s.ship_ids) for s in scenes.values()) == ships
        _, original_hits = track_alerts(marked["original"], scenes, RAW)
        methods = {}
        for arm, rows in marked.items():
            obs = {d: [line[:2] for line in individual] for d, individual in rows.items()}
            points = {m: lock["working_points"][arm][m]["threshold"] if lock["working_points"][arm][m] else None
                      for m in MODES}
            points.update(original_high_recall=RAW, original_strict=STRICT)
            locked = {k: earlier_score.snapshot(obs, t, ships, area) for k, t in points.items()}
            ranked = earlier_score.summarize(obs, ships, area)
            sensitivity = {m: earlier_score.snapshot(
                obs, lock["conservative"][arm][m]["threshold"] if lock["conservative"][arm][m] else None,
                ships, area, conservative=True) for m in ("cal_strict", "cal_recall80")}
            _, new_hits = track_alerts(rows, scenes, points["cal_recall80"])
            methods[arm] = dict(locked=locked, conservative_locked=sensitivity,
                                retrospective={m: earlier_score.snapshot(obs, ranked[m], ships, area)
                                               for m in ("cal_recall80", "area", "area_precision90")},
                                by_support={k: {d: {w: partition(rows[d], mask, points[k])
                                                   for w, mask in wmask.items()} for d, wmask in windows.items()}
                                            for k in ("original_high_recall", "cal_recall80")},
                                turnover=turnover(original_hits, new_hits, scenes))
        expected = audit.read(PUBLIC / "west_object_identity_factorization/results.json")["scopes"][scope]["methods"]
        for arm, old in (("original", "original"), ("prior_factor", "factor_observed_common_amplitude")):
            observed = methods[arm]["locked"]["original_high_recall"]
            assert observed == expected[old]["shared_baseline_thresholds"]["high_recall"]
        assert methods["prior_factor"]["locked"]["cal_recall80"] == (
            expected["factor_observed_common_amplitude"]["own_early_working_points"]["cal_recall80"])
        budget = int(area // 1000)
        limits = {}
        for arm, days in partial_banks.items():
            points = {"original_high_recall": RAW}
            for mode in ("cal_strict", "cal_recall80"):
                point = lock["working_points"][arm][mode]
                points[mode] = None if point is None else point["threshold"]
            limits[arm] = optimistic_bounds(days, budget, points)
        results[scope] = dict(area_km2=area, known_ships=ships, extra_budget=budget,
                              coverage=coverage, methods=methods,
                              arbitrary_rescore_only_where_256_missing=limits)
    save(output, dict(lock_sha256=sha256(lock_bytes).hexdigest(), preserved_baseline_and_prior=True,
                      official_confirmation_scored=False, scopes=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("calibrate", "evaluate"))
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("output", type=Path, nargs="?")
    a = p.parse_args()
    if a.step == "calibrate":
        calibrate(a.data, a.project, a.lock)
    else:
        assert a.output is not None and a.output != a.lock
        evaluate(a.data, a.project, a.lock, a.output)
