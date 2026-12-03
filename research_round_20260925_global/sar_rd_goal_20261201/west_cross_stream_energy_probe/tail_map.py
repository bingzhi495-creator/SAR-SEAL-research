"""Same-support multiscale empirical upper tails on co-registered image windows."""
import numpy as np

CELL_M = 20
RADIUS_CELLS = 16
CORE = slice(RADIUS_CELLS - 2, RADIUS_CELLS + 3)
H, V = np.ogrid[-16:17, -16:17]
SQUARED_M = CELL_M**2 * (H**2 + V**2)
RINGS = tuple((SQUARED_M > lower**2) & (SQUARED_M <= upper**2)
              for lower, upper in ((80, 160), (160, 240), (240, 320)))
X, Y = np.ogrid[-2:3, -2:3]
CORE_RADII = np.maximum(abs(X), abs(Y))
CORE_RINGS = (CORE_RADII == 1, CORE_RADII == 2)


def percentile(core, background):
    ordered = np.sort(background)
    if not len(ordered) or not np.isfinite(core).all() or not np.isfinite(ordered).all():
        raise ValueError("Tail comparisons require an observed core and finite background")
    below = np.searchsorted(ordered, core, side="left")
    through = np.searchsorted(ordered, core, side="right")
    return (below + through) / (2 * len(ordered))


def margins(core, rings, cutoff):
    per_scale = np.stack([percentile(core, r) for r in rings])
    tails = np.maximum(per_scale - cutoff, 0.) / (1. - cutoff)
    return tails[0], np.cbrt(np.prod(tails, axis=0))


def joint_residual(rd, focus):
    acc = 0.
    for ring in CORE_RINGS:
        a, b = rd[ring], focus[ring]
        acc += np.dot(a - a.mean(), b - b.mean())
    return acc / rd.size


def readout(rd, focus, mask):
    common = [mask & ring for ring in RINGS]
    support = np.array([v.sum() / ring.sum() for v, ring in zip(common, RINGS, strict=True)])
    if not mask[CORE, CORE].all() or np.any(support < .6):
        return None
    a, b = rd[CORE, CORE], focus[CORE, CORE]
    ar, br = [rd[m] for m in common], [focus[m] for m in common]
    near_a, keep_a = margins(a, ar, .85)
    near_b, keep_b = margins(b, br, .85)
    _, stricter_a = margins(a, ar, .90)
    _, stricter_b = margins(b, br, .90)
    contrast = [np.percentile(x, 90) - np.median(y[0]) for x, y in ((a, ar), (b, br))]
    marginal = [x.mean() for x in (keep_a, keep_b, near_a, near_b)]
    features = [
        joint_residual(keep_a, keep_b), joint_residual(keep_a, np.rot90(keep_b)),
        joint_residual(near_a, near_b),
    ]
    strict = [joint_residual(stricter_a, stricter_b),
              joint_residual(stricter_a, np.rot90(stricter_b))]
    return contrast, [*marginal, *support], features, strict
