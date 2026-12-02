"""Three-date local GRD contrasts with reflection-matched historical support."""

import numpy as np

DISK_M = 160.
RING_M = (240., 360.)
MATCH_M = 60.
MIN_SUPPORT = .90
EPS = 1e-6
FIELD_NAMES = ("current_strength", "current_center", "past_global_persistence",
               "past_persistence", "past_persistence_mirror", "novelty",
               "novelty_mirror", "center_novelty", "mirror_separation_m")


def evidence(values, offsets):
    """Return candidate-length arrays from ordered [past12, past24, current] dB.

    Every date is normalized by its own median over a common physical ring.
    Return NaN for score features without common support and False in ready.
    The true and mirror controls keep the current measurement and change only
    the positions queried in the two earlier scenes.
    """
    data = np.asarray(values, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    if (data.ndim != 3 or data.shape[0] != 3 or offsets.shape != (data.shape[2], 2)
            or not np.isfinite(offsets).all()):
        raise ValueError("Expected values (3,candidates,offsets) and offsets (offsets,2)")
    radius = np.linalg.norm(offsets, axis=1)
    inner = np.flatnonzero(radius <= DISK_M + EPS)
    ring = (radius >= RING_M[0] - EPS) & (radius <= RING_M[1] + EPS)
    if not len(inner) or not ring.any():
        raise ValueError("Expected a 160 m disk and a 240-360 m background ring")
    inner = inner[np.argsort(radius[inner], kind="stable")]
    local = offsets[inner]
    point_rows = {tuple(np.round(x, 6)): i for i, x in enumerate(local)}
    if len(point_rows) != len(inner) or (0., 0.) not in point_rows:
        raise ValueError("The disk needs one observed-position offset and no duplicates")
    try:
        mirror = np.array([point_rows[tuple(np.round(-x, 6))] for x in local])
    except KeyError as failure:
        raise ValueError("The disk offsets must have reflection partners") from failure
    center = point_rows[0., 0.]
    neighbor = np.linalg.norm(local[:, None] - local[None, :], axis=2) <= MATCH_M + EPS
    n_all = len(data[0])

    # The mirror is one-to-one on both the sampled disk and its usable subset.
    common = np.isfinite(data).all(axis=0)
    disk = common[:, inner]
    disk = disk & disk[:, mirror]
    ring_mask = common[:, ring]
    disk_fraction = disk.mean(axis=1)
    ring_fraction = ring_mask.mean(axis=1)
    adequate = (disk_fraction >= MIN_SUPPORT) & (ring_fraction >= MIN_SUPPORT) & disk[:, center]
    ready = np.zeros(n_all, dtype=bool)
    summary = {name: np.full(n_all, np.nan) for name in FIELD_NAMES}
    short_support = np.full(n_all, np.nan)
    summary.update(ready=ready, disk_fraction=disk_fraction,
                   ring_fraction=ring_fraction, local_fraction=short_support)
    selected = np.flatnonzero(adequate)
    if not len(selected):
        return summary

    disk = disk[selected]
    ring_input = np.where(ring_mask[selected][None, :, :], data[:, selected][:, :, ring], np.nan)
    med = np.nanmedian(ring_input, axis=2)
    adjustment = data[:, selected][:, :, inner] - med[:, :, None]
    p = np.argmax(np.where(disk, adjustment[2], -np.inf), axis=1)
    reflected = mirror[p]
    here = neighbor[p]
    there = neighbor[reflected]
    possible = here.sum(axis=1)
    usable = here & disk
    mirrored = there & disk
    np.testing.assert_array_equal(there.sum(axis=1), possible)
    np.testing.assert_array_equal(mirrored.sum(axis=1), usable.sum(axis=1))
    fraction = usable.sum(axis=1) / possible
    short_support[selected] = fraction
    accepted = fraction >= MIN_SUPPORT
    valid_rows = selected[accepted]
    ready[valid_rows] = True
    if not len(valid_rows):
        return summary

    current = adjustment[2, np.flatnonzero(accepted), p[accepted]]
    by_which = np.where(usable[accepted][None, :, :], adjustment[:2, accepted], -np.inf).max(axis=2)
    by_other = np.where(mirrored[accepted][None, :, :], adjustment[:2, accepted], -np.inf).max(axis=2)
    all_past = np.where(disk[accepted][None, :, :], adjustment[:2, accepted], -np.inf).max(axis=2)
    middle = adjustment[:, accepted, center]
    fields = (current, middle[2], all_past.min(axis=0), by_which.min(axis=0), by_other.min(axis=0),
              current - by_which.max(axis=0), current - by_other.max(axis=0),
              middle[2] - middle[:2].max(axis=0),
              np.linalg.norm(local[p[accepted]] - local[reflected[accepted]], axis=1))
    for name, numbers in zip(FIELD_NAMES, fields, strict=True):
        summary[name][valid_rows] = numbers
    return summary

