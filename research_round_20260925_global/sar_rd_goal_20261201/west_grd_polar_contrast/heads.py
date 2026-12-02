"""Train equal-slot conditional ship heads for real versus reflected polar measurements."""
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

from extract_polar import READ_FLOOR, read_calls
from extract_current import audit
from polar_features import DIAGNOSTIC_FIELDS, MARGINAL_FIELDS, MIRROR_FIELDS, PAIR_FIELDS

CENTER_ARMS = ("dn_center", "sigma_center")
ARMS = ("vh_head", "marginals", "aligned", "mirrored", *CENTER_ARMS)
TRAIN_DAY = "20200724"
ROLE_MASS = np.array([.2, .4, .4])


@dataclass
class Bank:
    calls: np.ndarray
    solo: np.ndarray
    solo_peak: np.ndarray
    ready: np.ndarray
    marginal: np.ndarray
    real: np.ndarray
    mirror: np.ndarray
    diagnostics: np.ndarray
    center_ready: np.ndarray
    center_dn: np.ndarray
    center_sigma: np.ndarray


def open_bank(data, project, day, scope):
    source = audit.ordinary(data / HERE.name / f"{day}_polar.npz")
    with np.load(source, allow_pickle=False) as a:
        def get(name):
            return a[f"{scope}_{name}"]

        calls, solo, solo_peak, ready = (get(k) for k in ("calls", "vh_solo", "vh_solo_peak", "ready"))
        marginal, true, false, diag = (np.column_stack([get(k) for k in fields]) for fields in
                                       (MARGINAL_FIELDS, PAIR_FIELDS, MIRROR_FIELDS, DIAGNOSTIC_FIELDS))
    other, _, _ = read_calls(data, project, day, scope)
    np.testing.assert_array_equal(calls, other)
    assert ready.dtype == solo.dtype == bool and ready.shape == solo.shape == (len(calls),)
    assert (ready <= solo).all() and np.all(calls[solo, 0] >= READ_FLOOR)
    assert np.isfinite(solo_peak[solo]).all() and np.isnan(solo_peak[~solo]).all()
    for data_block in (marginal, true, false, diag):
        assert np.isfinite(data_block[ready]).all() and np.isnan(data_block[~ready]).all()
    signal = audit.ordinary(data / HERE.name / f"{day}_centers.npz")
    with np.load(signal, allow_pickle=False) as payload:
        np.testing.assert_array_equal(calls, payload[f"{scope}_calls"])
        available, dn, sigma = (payload[f"{scope}_{kind}"] for kind in ("ready", "dn", "sigma"))
    assert available.shape == ready.shape and available.dtype == bool and (available <= ready).all()
    for item in (dn, sigma):
        assert item.shape == (len(calls), 2)
        assert np.isfinite(item[available]).all() and np.isnan(item[~available]).all()
    return Bank(calls, solo, solo_peak, ready, marginal, true, false, diag, available, dn, sigma)


def design(bank, row, arm):
    orig = bank.calls[row, 0]
    marg = bank.marginal[row].copy()
    if arm == "vh_head":
        unseen = [i for i, label in enumerate(MARGINAL_FIELDS) if label.startswith("vv")]
        marg[:, unseen] = 0.
    if arm == "aligned" or arm in CENTER_ARMS:
        paired = bank.real[row]
    elif arm == "mirrored":
        paired = bank.mirror[row]
    else:
        paired = np.zeros((len(marg), len(PAIR_FIELDS)))
    if arm == "dn_center":
        center = bank.center_dn[row]
    elif arm == "sigma_center":
        center = bank.center_sigma[row]
    else:
        center = np.zeros((len(marg), 2))
    return np.column_stack([orig, marg, paired, center])


def fit(data, project):
    bank = open_bank(data, project, TRAIN_DAY, "train")
    ids, roles, notes = labelled(data, project, TRAIN_DAY, bank.calls)
    models, audits = {}, {}
    for name in ARMS:
        use = (bank.center_ready if name in CENTER_ARMS else bank.ready)[ids]
        selected, y = ids[use], roles[use]
        counts = np.bincount(y, minlength=3)
        if (counts == 0).any() and name in CENTER_ARMS:
            models[name] = None
            audits[name] = dict(training_roles=counts.tolist(), fitted=False)
            continue
        assert (counts > 0).all()
        weights = ROLE_MASS[y] / counts[y]
        x = design(bank, selected, name)
        mean, std = x.mean(axis=0), x.std(axis=0)
        useful = std > 1e-9
        std[~useful] = 1.
        a = np.column_stack([np.ones(len(x)), (x - mean) / std])
        start = np.zeros(2 * a.shape[1])
        objective = lambda w: loss(w, a, y, weights, "factor")
        probe = np.linspace(-.05, .05, len(start))
        numerical_error = check_grad(lambda w: objective(w)[0], lambda w: objective(w)[1], probe)
        best = minimize(objective, start, jac=True, method="L-BFGS-B",
                        options=dict(maxiter=MAX_ITERATIONS, ftol=1e-13, gtol=5e-9))
        assert numerical_error < 1e-6 and best.success and best.fun < objective(start)[0]
        model = Head("factor", name, mean, std, best.x.reshape(-1, 2))
        _, presence, identity = model.apply(x)
        known = y > 0
        audits[name] = dict(coefficient_slots=len(start), effective_dimensions=int(useful.sum()),
                           fitted=True, training_roles=counts.tolist(),
                           optimizer_steps=int(best.nit), gradient_error=float(numerical_error),
                           known_ship_vs_known_nonship_auc_training=float(roc_auc_score(y[known] == 2, identity[known])),
                           object_vs_weak_auc_training=float(roc_auc_score(known, presence)))
        models[name] = model
    return models, dict(day=TRAIN_DAY, old_selection=notes,
                        iteration_limit=MAX_ITERATIONS, reg=RIDGE, fitted=audits)


def scores(bank, models):
    weak = np.where(bank.solo, np.clip((8. - bank.solo_peak) / 8., 0., 1.), 0.)
    table = {"original": np.zeros(len(weak)), "single_vh_weak": weak}
    for name, model in models.items():
        fallback = table["aligned"] if name in CENTER_ARMS else weak
        available = bank.center_ready if name in CENTER_ARMS else bank.ready
        result = fallback.copy()
        if model is not None and available.any():
            model_score, _, _ = model.apply(design(bank, available, name))
            result[available] = 1. - model_score
        np.testing.assert_array_equal(result[~available], fallback[~available])
        table[name] = result
    return table

