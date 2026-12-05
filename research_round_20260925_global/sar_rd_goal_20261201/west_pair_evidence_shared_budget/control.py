"""Build a matched-availability negative control without using candidate identities."""

from collections import defaultdict

import numpy as np


def counterfactual(inherited, residual, short, old):
    if not (inherited.shape == residual.shape == short.shape == old.shape):
        raise ValueError("Expected identical candidate arrays")
    active = short | old
    if not np.array_equal(np.isfinite(residual), active) or not np.isfinite(inherited).all():
        raise ValueError("Inherited scores and paired availability disagree")
    by_cell = defaultdict(list)
    buckets = np.floor(inherited / 0.25).astype(np.int64)
    for index in np.flatnonzero(active):
        by_cell[(buckets[index], short[index], old[index])].append(index)
    swapped = residual.copy()
    changed = 0
    for rows in by_cell.values():
        values = residual[rows]
        swapped[rows] = np.roll(values, len(rows) // 2)
        changed += int(np.count_nonzero(swapped[rows] != values))
    return swapped, dict(groups=len(by_cell), available=int(active.sum()), changed=changed)
