"""Fit equal-capacity ship readouts on repeated signed range-Doppler structure."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import check_grad, minimize
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_paired_identity_distill"))
from student import EARLY, audit, labelled, read_rd
from models import Head, RIDGE, MAX_ITERATIONS, loss

ARMS = ("score_only", "marginals", "unsigned_repeat", "true_repeat", "wrong_frequency", "matched_donor")
AMPLITUDES = (0., .25, .5, 1., 2.)
COMMON_WIDTH = .5
LABEL_WEIGHTS = np.array([.2, .4, .4])


@dataclass
class Bank:
    calls: np.ndarray
    values: np.ndarray
    measured: np.ndarray
    swath: np.ndarray
    nominal: np.ndarray
    donors: np.ndarray

    @property
    def ready(self):
        return self.donors >= 0


def repeat_products(tilt):
    assert tilt.ndim == 3 and tilt.shape[1:] == (2, 2)
    first, last = tilt.transpose(1, 0, 2)
    same = (first * last).mean(axis=1)
    crossed = (first * last[:, ::-1]).mean(axis=1)
    return np.column_stack([same, crossed])


def read_bank(data, day, scope):
    from controls import matched_donors

    file = audit.ordinary(data / HERE.name / f"{day}_tilt.npz")
    with np.load(file, allow_pickle=False) as a:
        calls, values, before, beam = (a[f"{scope}_{k}"] for k in ("calls", "values", "measured", "swath"))
        key = f"{scope}_nominal"
        nominal = a[key] if key in a.files else np.zeros(len(calls), dtype=bool)
    observed, _ = read_rd(data, day, scope)
    np.testing.assert_array_equal(calls, observed)
    n = len(calls)
    assert values.shape == (n, 2, 2, 2, 4)
    assert before.shape == nominal.shape == beam.shape == (n,)
    assert before.dtype == nominal.dtype == bool and (nominal <= before).all()
    assert np.array_equal(before, np.isin(beam, [1, 2, 3]))
    assert np.isfinite(values[before]).all()
    assert (abs(values[before, ..., 0]) <= 1.00001).all()
    assert ((0 <= values[before, ..., 1:3]) & (values[before, ..., 1:3] <= 4.00001)).all()
    assert ((0 <= values[before, ..., 3]) & (values[before, ..., 3] <= 1.00001)).all()
    source = matched_donors(calls, np.column_stack([before, nominal]), beam, available=before,
                            tolerance=.15, seed=20261203 + int(day))
    ready = source >= 0
    assert (ready <= before).all()
    np.testing.assert_array_equal(ready, np.isin(np.arange(n), source[ready]))
    ids = np.flatnonzero(ready)
    assert (source[ready] != ids).all()
    np.testing.assert_array_equal(beam[ids], beam[source[ready]])
    np.testing.assert_array_equal(nominal[ids], nominal[source[ready]])
    assert (abs(calls[ids, 0] - calls[source[ready], 0]) <= .15000001).all()
    return Bank(calls, values, before, beam, nominal, source)


def current_covariance(bank, rows, arm):
    true = bank.values[rows, 0, :, :, 0]
    if arm in ("score_only", "marginals"):
        return np.zeros((len(true), 2))
    if arm == "unsigned_repeat":
        return repeat_products(abs(true))
    if arm == "wrong_frequency":
        return repeat_products(bank.values[rows, 1, :, :, 0])
    if arm == "matched_donor":
        other = bank.donors[rows]
        assert (other >= 0).all()
        true = true.copy()
        true[:, 1] = bank.values[other, 0, 1, :, 0]
    return repeat_products(true)


def design(bank, rows, arm):
    actual = bank.values[rows, 0]
    n = len(actual)
    scalars = np.zeros((n, 13)) if arm == "score_only" else np.column_stack(
        [actual[:, :, :, 1:].reshape(n, 12), abs(actual[:, :, :, 0]).mean((1, 2))])
    combined = current_covariance(bank, rows, arm)
    return np.column_stack([bank.calls[rows, 0], scalars, combined])


def cover(bank):
    count = int(bank.ready.sum())
    original_cut = bank.calls[:, 0] >= -2.3752784729003906
    packed = dict(candidates=len(bank.calls), actual=int(bank.measured.sum()),
                  nominal=int(bank.nominal.sum()), common=count, raw_high_total=int(original_cut.sum()),
                  raw_high_measured=int((original_cut & bank.measured).sum()),
                  raw_high_common=int((original_cut & bank.ready).sum()))
    if count:
        q = abs(bank.calls[bank.ready, 0] - bank.calls[bank.donors[bank.ready], 0])
        packed["donor_absolute_score_gap"] = np.quantile(q, [.5, .9, 1.]).tolist()
    return packed


def fit(data, project):
    day = EARLY[1]
    bank = read_bank(data, day, "train")
    rows, outcomes, notes = labelled(data, project, day, bank.calls)
    use = bank.ready[rows]
    subset, y = rows[use], outcomes[use]
    frequencies = np.bincount(y)
    assert len(frequencies) == 3 and (frequencies > 0).all()
    balance = LABEL_WEIGHTS[y] / frequencies[y]
    models, records = {}, {}
    for arm in ARMS:
        x = design(bank, subset, arm)
        mean, sd = x.mean(0), x.std(0)
        sd[sd <= 1e-9] = 1.
        a = np.column_stack([np.ones(len(x)), (x - mean) / sd])

        def objective(w):
            return loss(w, a, y, balance, "factor")

        initial = np.zeros(2 * a.shape[1])
        point = np.linspace(-.03, .03, len(initial))
        finite = check_grad(lambda w: objective(w)[0], lambda w: objective(w)[1], point)
        opt = minimize(objective, initial, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=MAX_ITERATIONS, ftol=1e-13, gtol=5e-9))
        assert finite < 1e-6 and opt.success and opt.fun < objective(initial)[0]
        clf = Head("factor", arm, mean, sd, opt.x.reshape(-1, 2))
        models[arm] = clf
        known = y > 0
        out = clf.apply(x)[2]
        records[arm] = dict(parameter_slots=len(initial), steps=int(opt.nit),
                            finite_difference_error=float(finite),
                            training_ship_vs_nonship_auc=float(roc_auc_score(y[known] == 2, out[known])))
    report = dict(training_day=day, training_reference=notes, measured=cover(bank),
                  common_weak_nonship_and_ship=frequencies.tolist(), arms=records, l2=RIDGE,
                  original_score_and_same_physical_margins=True)
    return models, report


def penalties(bank, models):
    keep = bank.ready
    arms = {}
    for name, clf in models.items():
        v = np.zeros(len(bank.calls))
        if keep.any():
            v[keep] = 1. - clf.apply(design(bank, np.flatnonzero(keep), name))[0]
        assert np.all((0 <= v) & (v <= 1))
        arms[name] = v
    return arms
