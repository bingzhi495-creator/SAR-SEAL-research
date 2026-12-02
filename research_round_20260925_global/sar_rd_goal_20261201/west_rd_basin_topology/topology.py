"""Topology of the actually measured local CNN field on the retained RD candidate grid."""

import numpy as np
from scipy.ndimage import label

RADIUS_CELLS = 12
SIDE = 2 * RADIUS_CELLS + 1
DROPS = (.15, .30, .60, 1.20)
MIN_SUPPORT = .60
SEEDS = (271, 619)
Y, X = np.mgrid[-RADIUS_CELLS:RADIUS_CELLS+1, -RADIUS_CELLS:RADIUS_CELLS+1]
SQUARED = X**2 + Y**2
DISK = SQUARED <= RADIUS_CELLS**2
DISTANCE = np.sqrt(SQUARED) / RADIUS_CELLS
STRUCTURE = np.zeros((3, 3, 3), dtype=bool)
STRUCTURE[1] = np.array([[False, True, False], [True, True, True], [False, True, False]])
FEATURES = tuple(f"{f}_drop_{drop:g}" for drop in DROPS
                 for f in ("connected_share", "connected_radius"))
BRANCHES = ("true", *[f"ring_{seed}" for seed in SEEDS])


def radial_shuffle(views, coords, day, seed):
    """Permute the actually finite values among exactly equal radius squares."""
    result = views.copy()
    pts = result.reshape(len(views), -1)
    shell = SQUARED.ravel()
    for flat, (row, col) in zip(pts, coords):
        observed = np.flatnonzero(np.isfinite(flat))
        rng = np.random.default_rng(np.random.SeedSequence([seed, int(day), int(row), int(col)]))
        order = np.argsort(shell[observed], kind="stable")
        shuffled = np.lexsort((rng.random(len(observed)), shell[observed]))
        target, donor = observed[order], observed[shuffled]
        flat[target] = flat[donor]
    return result


def summarize(views):
    """Read area share and reach of the candidate-centered component at each level."""
    values = np.empty((len(views), len(FEATURES)), dtype=np.float32)
    eligible = np.isfinite(views)
    center = views[:, RADIUS_CELLS, RADIUS_CELLS]
    assert np.isfinite(center).all()
    for i, drop in enumerate(DROPS):
        upper = eligible & (views >= center[:, None, None] - drop)
        components = label(upper, structure=STRUCTURE)[0]
        ids = components[:, RADIUS_CELLS, RADIUS_CELLS]
        assert np.all(ids > 0)
        joined = components == ids[:, None, None]
        values[:, 2*i] = joined.sum(axis=(1, 2)) / upper.sum(axis=(1, 2))
        values[:, 2*i+1] = np.max(DISTANCE * joined, axis=(1, 2))
    return values


def audit_crops(original, control):
    """Directly verify the center and all ring multisets on a fixed set of crops."""
    for a, b in zip(original, control):
        np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
        assert a[RADIUS_CELLS, RADIUS_CELLS] == b[RADIUS_CELLS, RADIUS_CELLS]
        for shell in np.unique(SQUARED[DISK]):
            select = (SQUARED == shell) & np.isfinite(a)
            np.testing.assert_array_equal(np.sort(a[select]), np.sort(b[select]))


def read(views, coords, day):
    assert len(views) == len(coords) and views.shape[1:] == (SIDE, SIDE)
    observed = np.isfinite(views)
    assert not np.any(observed & ~DISK)
    assert observed[:, RADIUS_CELLS, RADIUS_CELLS].all()
    coverage = observed.sum(axis=(1, 2)) / int(DISK.sum())
    ready = coverage >= MIN_SUPPORT
    values = np.full((len(views), len(BRANCHES), len(FEATURES)), np.nan, dtype=np.float32)
    if not ready.any():
        return dict(values=values, ready=ready, coverage=coverage, controls_verified=0)
    used, used_coords = views[ready], coords[ready]
    values[ready, 0] = summarize(used)
    independent = np.arange(min(2, len(used)))
    for i, seed in enumerate(SEEDS, start=1):
        control = radial_shuffle(used, used_coords, day, seed)
        values[ready, i] = summarize(control)
        audit_crops(used[independent], control[independent])
    return dict(values=values, ready=ready, coverage=coverage,
                controls_verified=len(independent)*len(SEEDS))
