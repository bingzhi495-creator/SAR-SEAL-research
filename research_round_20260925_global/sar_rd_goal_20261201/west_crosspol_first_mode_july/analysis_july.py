"""Condition on original score and receives powers with matched and blocked checks."""
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ARMS = ("actual", "shift_vh", "scramble_vh")
CALIPERS = ((.25, 6.), (.15, 3.), (.35, 9.))


def pair_up(role, swath, covariates, cap):
    paired = []
    for iw in np.unique(swath):
        ship = np.flatnonzero((role == 2) & (swath == iw))
        other = np.flatnonzero((role == 1) & (swath == iw))
        if not len(ship) or not len(other):
            continue
        gap = np.abs(covariates[ship, None] - covariates[other]) / cap
        legal = (gap <= 1.).all(axis=2)
        penalty = 3 * (len(ship) + 1)
        cost = np.where(legal, gap.sum(axis=2), 2 * penalty)
        i, j = linear_sum_assignment(cost)
        keep = legal[i, j]
        paired.extend(zip(ship[i[keep]], other[j[keep]], strict=True))
    out = np.asarray(paired, dtype=int).reshape(-1, 2)
    assert np.unique(out).size == out.size
    return out


def matched_report(role, swath, covariates, vals):
    by_design = {}
    for index, (score, db) in enumerate(CALIPERS):
        a, b = pair_up(role, swath, covariates, np.array([score, db, db])).T
        difference = vals[a] - vals[b]
        covariate_diff = covariates[a] - covariates[b]
        scores = {}
        for i, arm in enumerate(ARMS):
            v = difference[:, i]
            above, below = np.count_nonzero(v > 1.e-10), np.count_nonzero(v < -1.e-10)
            scores[arm] = dict(
                ship_minus_nonship_median=float(np.median(v)) if len(v) else None,
                positive=int(above), negative=int(below), tie=int(len(v) - above - below),
                two_sided_sign_p=float(binomtest(above, above + below).pvalue) if above + below else None)
        by_design["primary" if index == 0 else ("tighter" if index == 1 else "wider")] = dict(
            pairs=len(a), by_swath=dict(Counter(swath[a])), score_caliper=score, power_db_caliper=db,
            median_signed_covariate_difference=np.median(covariate_diff, axis=0).tolist() if len(a) else None,
            median_abs_covariate_difference=np.median(abs(covariate_diff), axis=0).tolist() if len(a) else None,
            result=scores,
        )
    return by_design


def cv_report(role, swath, covariates, vals, groups):
    n = min(5, len(np.unique(groups)))
    y = role == 2
    if n < 2 or len(np.unique(y)) < 2:
        return None
    base = np.column_stack((covariates, swath == "1", swath == "2"))
    arms = {"score_and_powers": base,
            **{arm: np.column_stack((base, vals[:, i])) for i, arm in enumerate(ARMS)}}
    result = {}
    split = list(GroupKFold(n_splits=n).split(base, y, groups))
    if not all(len(np.unique(y[train])) == 2 for train, _ in split):
        return None
    fold_counts = [[int(y[test].sum()), int((~y[test]).sum())] for _, test in split]
    for name, x in arms.items():
        predictions = np.full(len(y), np.nan)
        coefficients = []
        for train, test in split:
            assert not set(groups[train]) & set(groups[test])
            scale = StandardScaler().fit(x[train])
            model = LogisticRegression(max_iter=300).fit(scale.transform(x[train]), y[train])
            predictions[test] = model.predict_proba(scale.transform(x[test]))[:, 1]
            if name != "score_and_powers":
                coefficients.append(float(model.coef_[0, -1]))
        assert np.isfinite(predictions).all()
        result[name] = dict(
            auc=float(roc_auc_score(y, predictions)), logloss=float(log_loss(y, predictions)),
            feature_coefficient_by_fold=coefficients,
        )
    return dict(geographic_blocks=len(np.unique(groups)), fold_ship_nonship_counts=fold_counts,
                pooled_out_of_fold=result)
