"""Fit equally sized current-GRD scoring heads on the registered July training block."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import check_grad, minimize
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_paired_identity_distill"))
from student import labelled
from models import Head, MAX_ITERATIONS, RIDGE, loss
from current_features import BASE_FEATURES, LOCAL_FEATURES, SHAPE_FEATURES, WINDOWS
from extract_current import audit, read_calls

TRAIN_DAY = "20200724"
MODES = ("amplitude", "disk", "local", "east", "west")
ROLE_WEIGHTS = np.array([.2, .4, .4])
FIXED = .5
WIDTHS = (0., .25, .5, 1., 2.)


@dataclass
class Features:
    calls: np.ndarray
    ready: np.ndarray
    pair_ready: np.ndarray
    old_ready: np.ndarray
    old_peak: np.ndarray
    base: np.ndarray
    disk: np.ndarray
    local: dict


def current_inputs(data, project, day, scope):
    f = audit.ordinary(data / HERE.name / f"{day}_current.npz")
    with np.load(f, allow_pickle=False) as rows:
        def get(name):
            return rows[f"{scope}_{name}"]

        saved = get("calls")
        ready, pair_ready, old_ready, old_peak = (get(n) for n in ("ready", "pair_ready", "old_ready", "old_peak"))
        baseline = np.column_stack([get(name) for name in BASE_FEATURES])
        shape = np.column_stack([get(name) for name in SHAPE_FEATURES])
        local = {window: np.column_stack([get(f"{window}_{name}") for name in LOCAL_FEATURES]) for window in WINDOWS}
    calls, _, _ = read_calls(data, project, day, scope)
    np.testing.assert_array_equal(saved, calls)
    assert all(x.dtype == bool and x.shape == (len(calls),) for x in (ready, pair_ready, old_ready))
    assert np.all(pair_ready <= ready)
    assert np.isfinite(old_peak[old_ready]).all() and np.isnan(old_peak[~old_ready]).all()
    assert all(np.isfinite(x[ready]).all() and np.isnan(x[~ready]).all() for x in (baseline, shape))
    assert all(np.isfinite(x[pair_ready]).all() and np.isnan(x[~pair_ready]).all() for x in local.values())
    return Features(calls, ready, pair_ready, old_ready, old_peak, baseline, shape, local)


def design(bank, keep, mode):
    rows = bank.base[keep]
    n = len(rows)
    shape = bank.disk[keep] if mode != "amplitude" else np.zeros((n, len(SHAPE_FEATURES)))
    window = np.zeros((n, len(LOCAL_FEATURES))) if mode in ("amplitude", "disk") else bank.local[mode][keep]
    return np.column_stack([bank.calls[keep, 0], rows, shape, window])


def fit(data, project):
    bank = current_inputs(data, project, TRAIN_DAY, "train")
    indices, outcomes, cohort = labelled(data, project, TRAIN_DAY, bank.calls)
    ok = bank.pair_ready[indices]
    indices, y = indices[ok], outcomes[ok]
    counts = np.bincount(y)
    assert len(counts) == 3 and (counts > 0).all()
    weights = ROLE_WEIGHTS[y] / counts[y]
    models, receipts = {}, {}
    for mode in MODES:
        values = design(bank, indices, mode)
        mean, scale = values.mean(0), values.std(0)
        scale[scale <= 1e-9] = 1.
        x = np.column_stack([np.ones(len(values)), (values - mean) / scale])
        initial = np.zeros(2 * x.shape[1])
        objective = lambda w: loss(w, x, y, weights, "factor")
        probe = np.linspace(-.05, .05, len(initial))
        finite = check_grad(lambda w: objective(w)[0], lambda w: objective(w)[1], probe)
        result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                          options=dict(maxiter=MAX_ITERATIONS, ftol=1e-13, gtol=5e-9))
        assert finite < 1e-6 and result.success and result.fun < objective(initial)[0]
        model = Head("factor", mode, mean, scale, result.x.reshape(-1, 2))
        prob, present, identity = model.apply(values)
        receipts[mode] = dict(slots=len(initial), effective_feature_dimensions=int((values.std(0) > 1e-9).sum()),
                              steps=int(result.nit), finite_difference_error=float(finite),
                              fitted_ship_vs_known_nonship_auc=float(roc_auc_score(y[y > 0] == 2, identity[y > 0])),
                              fitted_object_vs_weak_auc=float(roc_auc_score(y > 0, present)))
        models[mode] = model
    return models, dict(original_training_selection=cohort, joint_ready_roles=counts.tolist(),
                        l2=RIDGE, optimization_limit=MAX_ITERATIONS, recipes=receipts)


def amplitude_penalty(mask, peak):
    return np.where(mask, np.clip((8. - peak) / 8., 0., 1.), 0.)


def penalties(bank, models):
    old = amplitude_penalty(bank.old_ready, bank.old_peak)
    same = amplitude_penalty(bank.ready & bank.old_ready, bank.base[:, 0])
    now = amplitude_penalty(bank.ready, bank.base[:, 0])
    choices = dict(original=np.zeros(len(now)), old3=old, common_current=same, current=now)
    alternate = bank.pair_ready
    for arm, model in models.items():
        out = now.copy()
        if alternate.any():
            probability, _, _ = model.apply(design(bank, alternate, arm))
            out[alternate] = 1. - probability
        assert np.array_equal(out[~alternate], now[~alternate])
        choices[arm] = out
    assert all(np.all((p >= 0.) & (p <= 1.)) for p in choices.values())
    return choices

