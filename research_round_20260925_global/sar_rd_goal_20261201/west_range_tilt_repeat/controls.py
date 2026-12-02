"""Matched no-self permutations for the temporal range–Doppler control."""

from collections import defaultdict

import numpy as np


def _cycles(scores, tolerance):
    """Find a maximum-cardinality cover by disjoint pairs and triples.

    Consider the selected vertices of any feasible derangement in score order.
    Adjacent scores in each connected component differ by at most tolerance.
    An even component can pair consecutive selected vertices. An odd component
    needs an edge between two odd-indexed vertices: without one the larger odd
    set would have to inject into the even set. Such an edge means the
    consecutive triple starting at its first vertex is feasible, and leaves
    even runs on either side. Each resulting pair or triple can be replaced
    by consecutive original rows within its own disjoint interval without
    increasing its span. Thus the sorted-prefix dynamic program can attain
    maximum cardinality without a dense assignment matrix.
    """
    size = len(scores)
    matched = np.zeros(size + 1, dtype=np.intp)
    total_difference = np.zeros(size + 1)
    decision = np.zeros(size + 1, dtype=np.int8)
    for stop in range(1, size + 1):
        matched[stop] = matched[stop - 1]
        total_difference[stop] = total_difference[stop - 1]
        for cycle_size in (2, 3):
            start = stop - cycle_size
            if start < 0:
                continue
            span = scores[stop - 1] - scores[start]
            if span > tolerance:
                continue
            count = matched[start] + cycle_size
            difference = total_difference[start] + 2. * span
            if (count > matched[stop]
                    or (count == matched[stop] and difference < total_difference[stop])):
                matched[stop] = count
                total_difference[stop] = difference
                decision[stop] = cycle_size
    stop = size
    while stop > 0:
        cycle_size = int(decision[stop])
        if cycle_size:
            yield slice(stop - cycle_size, stop)
        stop -= max(cycle_size, 1)


def matched_donors(calls, support, swath=None, *, date=None, available=None, tolerance=.15, seed=20261203):
    """Return a donor row per candidate, with -1 on the shared fallback rows.

    The original score is calls[:, 0]. Supply the actual Boolean support
    signature for each row and, when known, its date and swath. Date may be
    omitted when calling separately for each acquisition. The optional
    available mask can require additional geometry or exclude unknown swaths.
    All-false signatures, unmatched singletons and unmatched score tails have
    no donor. No class or identity fields are used.

    On donor >= 0, the donor indices are a permutation of the same rows.
    Apply it jointly to all second-half polarizations and feature fields to
    preserve their empirical multivariate distribution on the common subset.
    """
    values = np.asarray(calls)
    masks = np.asarray(support)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("Expected a two-dimensional candidate table with original scores in column zero.")
    scores = np.asarray(values[:, 0], dtype=float)
    n = len(scores)
    if masks.ndim < 1 or masks.shape[0] != n or masks.dtype != bool:
        raise ValueError("Expected candidate-aligned Boolean support.")
    if not np.isfinite(scores).all() or not np.isfinite(tolerance) or tolerance < 0.:
        raise ValueError("Expected finite scores and a nonnegative finite caliper.")
    result = np.full(n, -1, dtype=np.intp)
    if not n:
        return result

    flat = masks.reshape(n, -1)
    usable = flat.any(axis=1)
    if available is not None:
        available = np.asarray(available)
        if available.shape != (n,) or available.dtype != bool:
            raise ValueError("Explicit availability must be one Boolean per candidate.")
        usable &= available
    dates = np.broadcast_to(np.asarray(0 if date is None else date), (n,))
    swaths = np.broadcast_to(np.asarray(0 if swath is None else swath), (n,))
    signatures = np.packbits(flat, axis=1)
    groups = defaultdict(list)
    for i in np.flatnonzero(usable):
        groups[dates[i], swaths[i], signatures[i].tobytes()].append(i)

    rng = np.random.default_rng(seed)
    for indexes in groups.values():
        # Stable score order after a seeded tie shuffle.
        mixed = rng.permutation(indexes)
        order = mixed[np.argsort(scores[mixed], kind="stable")]
        for cycle in _cycles(scores[order], tolerance):
            rows = order[cycle]
            turn = -1 if len(rows) == 3 and rng.integers(2) else 1
            result[rows] = np.roll(rows, turn)
    return result
