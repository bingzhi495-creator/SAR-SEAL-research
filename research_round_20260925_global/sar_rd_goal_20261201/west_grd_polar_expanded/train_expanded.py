"""Test whether extra known May objects improve the July-focused identity head."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import check_grad, minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_grd_polar_contrast"))
from heads import (Bank, DIAGNOSTIC_FIELDS, Head, MARGINAL_FIELDS, MAX_ITERATIONS,
                   MIRROR_FIELDS, PAIR_FIELDS, READ_FLOOR, RIDGE, TRAIN_DAY,
                   audit, design, labelled, loss, read_calls)

from budget import make_plans
from extract_expanded import MAY, existing

ARMS = ("july_aligned", "july_repeat", "may_add", "may_matched_repeat", "may_mirrored")
TARGET_ROLES = {"20200511": [0, 14, 48], "20200514": [0, 37, 79]}


def open_bank(data, project, day, scope):
    with np.load(audit.ordinary(data / HERE.name / f"{day}_polar.npz"), allow_pickle=False) as bank:
        def get(name):
            return bank[f"{scope}_{name}"]

        calls, solo, peak, ready = (get(k) for k in ("calls", "vh_solo", "vh_solo_peak", "ready"))
        marginal, real, mirror, diagnostics = (
            np.column_stack([get(k) for k in fields]) for fields in
            (MARGINAL_FIELDS, PAIR_FIELDS, MIRROR_FIELDS, DIAGNOSTIC_FIELDS))
    original, _, _ = read_calls(data, project, day, scope)
    np.testing.assert_array_equal(calls, original)
    assert solo.dtype == ready.dtype == bool and (ready <= solo).all()
    assert (calls[solo, 0] >= READ_FLOOR).all()
    assert np.isfinite(peak[solo]).all() and np.isnan(peak[~solo]).all()
    for block in (marginal, real, mirror, diagnostics):
        assert np.isfinite(block[ready]).all() and np.isnan(block[~ready]).all()
    empty = np.full((len(calls), 2), np.nan)
    return Bank(calls, solo, peak, ready, marginal, real, mirror, diagnostics,
                np.zeros_like(ready), empty, empty)


def may_features(data, day):
    with np.load(audit.ordinary(data / HERE.name / f"{day}_may.npz"), allow_pickle=False) as item:
        ready = item["ready"]
        roles = item["roles"]
        calls = item["calls"]
        assert np.bincount(roles, minlength=3).tolist() == TARGET_ROLES[day]
        assert (calls[:, 0] >= existing.ORIGINAL_HIGH).all()
        marginal, real, mirror = (np.column_stack([item[k][ready] for k in fields])
                                  for fields in (MARGINAL_FIELDS, PAIR_FIELDS, MIRROR_FIELDS))
    shared = np.column_stack((calls[ready, 0], marginal))
    unused = np.zeros((len(shared), 2))
    designs = {mode: np.column_stack((shared, cross, unused))
               for mode, cross in (("aligned", real), ("mirrored", mirror))}
    assert all(np.isfinite(a).all() for a in designs.values())
    return designs, roles[ready]


def solve(objective, width):
    start = np.zeros(width)
    probe = np.linspace(-.05, .05, width)
    error = check_grad(lambda w: objective(w)[0], lambda w: objective(w)[1], probe)
    result = minimize(objective, start, jac=True, method="L-BFGS-B",
                      options=dict(maxiter=MAX_ITERATIONS, ftol=1e-13, gtol=5e-9))
    assert error < 1e-6 and result.success and result.fun < objective(start)[0]
    return result.x, dict(steps=int(result.nit), objective=float(result.fun), gradient_error=float(error))


def july_head(features, plan, mode):
    mean, std = features.mean(axis=0), features.std(axis=0)
    std[std <= 1e-9] = 1.
    x = matrix(features, mean, std)
    np.testing.assert_array_equal(plan.identity_weight[plan.roles > 0],
                                  plan.presence_weight[plan.roles > 0])
    weights, record = solve(lambda w: loss(w, x, plan.roles, plan.presence_weight, "factor"), 2 * x.shape[1])
    return Head("factor", mode, mean, std, weights.reshape(-1, 2)), record


def matrix(features, mean, std):
    return np.column_stack((np.ones(len(features)), (features - mean) / std))


def refit_identity(baseline, all_features, plan):
    use = plan.identity_weight > 0.
    x = matrix(all_features[plan.indices[use]], baseline.mean, baseline.scale)
    sample_weight = plan.identity_weight[use]
    ship = plan.roles[use] == 2

    def objective(weights):
        logits = x @ weights
        penalty = .5 * RIDGE * np.square(weights[1:]).sum()
        gradient = x.T @ (sample_weight * (expit(logits) - ship))
        gradient[1:] += RIDGE * weights[1:]
        return float(sample_weight @ (np.logaddexp(0., logits) - ship * logits) + penalty), gradient

    identity, record = solve(objective, x.shape[1])
    weights = baseline.weights.copy()
    weights[:, 1] = identity
    np.testing.assert_array_equal(weights[:, 0], baseline.weights[:, 0])
    return Head("factor", baseline.mode, baseline.mean, baseline.scale, weights), record


def known_auc(model, features, roles):
    _, _, identity = model.apply(features)
    return float(roc_auc_score(roles == 2, identity))


def fit(data, project):
    bank = open_bank(data, project, TRAIN_DAY, "train")
    rows, roles, selection = labelled(data, project, TRAIN_DAY, bank.calls)
    paired = bank.ready[rows]
    july_rows, july_roles = rows[paired], roles[paired]
    assert np.bincount(july_roles, minlength=3).tolist() == [64, 66, 69]
    may = {day: may_features(data, day) for day in MAY}
    may_roles = {day: may[day][1] for day in MAY}
    plans = make_plans(july_roles, may_roles)
    matched = make_plans(july_roles, may_roles,
                         july_repeat_eligible=bank.calls[july_rows, 0] >= existing.ORIGINAL_HIGH)
    july = {mode: design(bank, july_rows, mode) for mode in ("aligned", "mirrored")}
    all_designs = {mode: np.vstack([values, *(may[day][0][mode] for day in MAY)])
                   for mode, values in july.items()}
    baseline, baseline_audit = july_head(july["aligned"], plans["july_only"], "aligned")
    mirrored, mirror_audit = july_head(july["mirrored"], plans["july_only"], "mirrored")
    models = {"july_aligned": baseline}
    records = {"july_aligned": baseline_audit}
    specs = {
        "july_repeat": (baseline, plans["july_repeat"]),
        "may_add": (baseline, plans["may_add"]),
        "may_matched_repeat": (baseline, matched["july_repeat"]),
        "may_mirrored": (mirrored, plans["may_add"]),
    }
    for name, (head, plan) in specs.items():
        models[name], records[name] = refit_identity(head, all_designs[head.mode], plan)
    heldout = {}
    for day in MAY:
        [other] = [x for x in MAY if x != day]
        one_other = make_plans(july_roles, {other: may_roles[other]})["may_add"]
        fitted, _ = refit_identity(baseline, np.vstack([july["aligned"], may[other][0]["aligned"]]), one_other)
        heldout[day] = dict(training_may=other,
                            july_only_auc=known_auc(baseline, may[day][0]["aligned"], may_roles[day]),
                            july_plus_other_may_auc=known_auc(fitted, may[day][0]["aligned"], may_roles[day]))
    for name, model in models.items():
        records[name]["coefficient_slots"] = int(model.weights.size)
        records[name]["effective_features"] = int(np.count_nonzero(np.std(july[model.mode], axis=0) > 1e-9))
    high = bank.calls[july_rows, 0] >= existing.ORIGINAL_HIGH
    return models, dict(july_roles=np.bincount(july_roles).tolist(), july_selection=selection,
                        may_paired_roles={k: np.bincount(v, minlength=3).tolist() for k, v in may_roles.items()},
                        july_at_may_cut_roles=np.bincount(july_roles[high], minlength=3).tolist(),
                        estimated_iid_class_mass=[0., .4, .4], seed=20261203, iteration_limit=MAX_ITERATIONS,
                        l2=RIDGE, held_out_may=heldout, early_mirror_presence_head=mirror_audit, fits=records)


def scores(bank, models):
    weak = np.where(bank.solo, np.clip((8. - bank.solo_peak) / 8., 0., 1.), 0.)
    all_scores = {"original": np.zeros(len(weak)), "single_vh_weak": weak}
    for name, model in models.items():
        penalty = weak.copy()
        if bank.ready.any():
            model_score, _, _ = model.apply(design(bank, bank.ready, model.mode))
            penalty[bank.ready] = 1. - model_score
        all_scores[name] = penalty
    return all_scores
