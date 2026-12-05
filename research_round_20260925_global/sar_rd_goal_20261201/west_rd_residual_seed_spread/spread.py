"""Reallocate a fixed residual energy using three-seed spread or matched controls."""

from functools import partial

import numpy as np


FIXED = .25
TEMPERATURE = .1
BIN_WIDTH = .25


def permuted_weights(weights, margin, availability):
    score_bin = np.floor(margin / BIN_WIDTH).astype(int)
    groups = 4 * score_bin + availability
    out = weights.copy()
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        out[rows] = np.roll(weights[rows], len(rows)//2)
    return out


def weighted_output(values, weights):
    candidate = values * weights
    target = FIXED * np.linalg.norm(values, axis=1, keepdims=True)
    measured = np.linalg.norm(candidate, axis=1, keepdims=True)
    scale = np.divide(target, measured, out=np.zeros_like(target), where=measured > 0.)
    return candidate * scale


def predict(raw, margin, supports, *, mode):
    union = supports["union"]
    out = np.zeros_like(raw)
    if not union.any():
        return out, dict(supported=0)
    selected = raw[:, union]
    seeds = selected[1:]
    if len(seeds) != 3:
        raise ValueError("The spread comparison requires the three original seeded heads.")
    span = np.ptp(seeds, axis=0)
    weights = .5 + .5 * np.exp(-span / TEMPERATURE)
    changed = None
    if mode == "fixed":
        value = FIXED * selected
    else:
        if mode == "opposite":
            weights = 1.5 - weights
        if mode == "exchanged":
            availability = supports["short"][union].astype(int) + 2*supports["old"][union].astype(int)
            substituted = permuted_weights(weights, margin[union], availability)
            changed = int(np.count_nonzero(substituted != weights))
            weights = substituted
        value = weighted_output(selected, weights)
    out[:, union] = value
    norm = np.sqrt(np.mean(value**2, axis=1))
    fixed_norm = np.sqrt(np.mean((FIXED*selected)**2, axis=1))
    np.testing.assert_allclose(norm, fixed_norm, atol=1e-12)
    return out, dict(supported=int(union.sum()), rms_by_replica=norm.tolist(),
                     span_quantiles=np.quantile(span, [.1, .5, .9]).tolist(),
                     split_sign_count=int(((seeds.min(axis=0) < 0.) & (seeds.max(axis=0) > 0.)).sum()),
                     numerically_exchanged_weights=changed)


WEIGHT_READOUTS = {name: partial(predict, mode=mode) for name, mode in
                   (("fixed_quarter", "fixed"), ("seed_agreement", "agreement"),
                    ("seed_disagreement", "opposite"), ("seed_exchanged", "exchanged"))}

