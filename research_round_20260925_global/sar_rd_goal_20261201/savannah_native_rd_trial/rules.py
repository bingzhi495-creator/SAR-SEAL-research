"""Frozen association and held-out frequency-offset scoring."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def paired_scores(values):
    """Choose in one half and verify in the other, with an equal-sized reverse control."""
    if values.ndim != 3 or values.shape[:2] != (2, 7):
        raise ValueError("Expect two independent halves and seven ordered offsets")
    chosen = values.argmax(axis=1)
    best = values.max(axis=1)
    negate = np.array([0, 2, 1, 4, 3, 6, 5])
    columns = np.arange(values.shape[2])
    confirmed = []
    for arm in (chosen, negate[chosen]):
        a = np.minimum(best[0], values[1, arm[0], columns])
        b = np.minimum(best[1], values[0, arm[1], columns])
        confirmed.append((a+b)/2.)
    base = values[:, 0].min(axis=0)
    receipt = dict(first_nonzero=int((chosen[0] != 0).sum()), second_nonzero=int((chosen[1] != 0).sum()),
                   both_same_nonzero=int(((chosen[0] == chosen[1]) & (chosen[0] != 0)).sum()))
    return np.stack((base, *confirmed)), receipt


def match_count(distance, radius):
    """One point may account for at most one alarm and each alarm for at most one point."""
    references, alerts = distance.shape
    if not references or not alerts:
        return 0
    penalty = (references + 1.) * max(radius, 1.)
    good = distance <= radius
    cost = np.where(good, distance, 2. * penalty)
    row, col = linear_sum_assignment(np.column_stack((cost, np.full((references, references), penalty))))
    matched = col < alerts
    assert good[row[matched], col[matched]].all()
    return int(matched.sum())

