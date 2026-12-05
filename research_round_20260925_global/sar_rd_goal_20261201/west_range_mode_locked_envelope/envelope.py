"""Monotone candidate scores from already observed negative anchors."""
import numpy as np


def frontier(values):
    order = np.lexsort(tuple(-values[:, col] for col in reversed(range(values.shape[1]))))
    kept = np.empty_like(values)
    end = 0
    for i in order:
        row = values[i]
        if not np.all(kept[:end] >= row, axis=1).any():
            kept[end] = row
            end += 1
    return kept[:end].copy()


def fit_envelope(x, groups, charged):
    fitted = {}
    for group in np.unique(groups[charged]):
        values = x[(groups == group) & charged]
        available = np.isfinite(values)
        if not np.all(available == available[0]) or not available[0].any():
            raise ValueError("Unexpected calibration availability within a group")
        observed = values[:, available[0]]
        lower, upper = np.quantile(observed, [.25, .75], axis=0)
        spread = np.maximum(np.maximum(upper - lower, .05 * np.ptp(observed, axis=0)), 1e-5)
        fitted[int(group)] = (pad(frontier(observed), available[0]), spread)
    return fitted


def pad(observed, available):
    values = np.full((len(observed), len(available)), np.nan)
    values[:, available] = observed
    return values


def margins(x, groups, fitted):
    result = np.full(len(x), -np.inf)
    for group, (anchors, spread) in fitted.items():
        rows = np.flatnonzero(groups == group)
        use = np.isfinite(anchors[0])
        if not np.all(np.isfinite(x[rows]) == use):
            raise ValueError("Changed availability within a known group")
        reference = anchors[:, use]
        for start in range(0, len(rows), 128):
            ids = rows[start:start + 128]
            difference = (x[ids][:, None, use] - reference[None]) / spread
            result[ids] = difference.max(axis=2).min(axis=1)
    return result
