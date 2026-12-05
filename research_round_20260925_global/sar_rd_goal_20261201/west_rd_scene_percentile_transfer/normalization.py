"""Empirical score normalization without target scene labels."""
import numpy as np
from scipy.special import ndtri


MIN_LOCAL = 32


def sorted_finite(x):
    return [np.sort(col[np.isfinite(col)]) for col in x.T]


def reference(x, group):
    global_axes = sorted_finite(x)
    references = {None: global_axes}
    for label in np.unique(group):
        measured = sorted_finite(x[group == label])
        references[int(label)] = [local if len(local) >= MIN_LOCAL else entire
                                  for local, entire in zip(measured, global_axes, strict=True)]
    return references


def apply(x, group, bank, *, kind):
    if kind not in ("cdf", "robust"):
        raise ValueError("Use CDF or robust scaling")
    finite = np.isfinite(x)
    normalized = np.zeros(x.shape, dtype=float)
    for label in np.unique(group):
        axes = bank.get(int(label), bank[None])
        for j, anchors in enumerate(axes):
            rows = (group == label) & finite[:, j]
            if not rows.any() or not len(anchors):
                continue
            readouts = x[rows, j]
            if kind == "cdf":
                count = (np.searchsorted(anchors, readouts, side="left")
                         + np.searchsorted(anchors, readouts, side="right")) / 2
                normalized[rows, j] = ndtri((count + .5) / (len(anchors) + 1.))
            else:
                lo, center, hi = np.quantile(anchors, [.25, .5, .75])
                scale = max(hi - lo, .05 * np.ptp(anchors), 1e-5)
                normalized[rows, j] = (readouts - center) / scale
    return np.column_stack((np.clip(normalized, -6, 6), finite)).astype(np.float32)
