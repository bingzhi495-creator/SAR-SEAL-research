"""Discover and hold out a recurrent bright site on a shared measured disk."""
import numpy as np

DISK = 160.
NEAR = 40.
CONTRAST = 8.
SEPARATION = 6.
NAMES = ("two_history", "four_history", "rotated_history")


def layout(offsets):
    radius = np.linalg.norm(offsets, axis=1)
    disk = np.flatnonzero(radius <= DISK + 1e-6)
    disk = disk[np.lexsort((offsets[disk, 0], offsets[disk, 1], radius[disk]))]
    xy = offsets[disk]
    assert np.array_equal(xy[0], [0., 0.])
    sites = {tuple(rc): i for i, rc in enumerate(xy)}
    permutes, point = [], xy.copy()
    for _ in range(4):
        permutes.append(np.array([sites[tuple(x)] for x in point]))
        point = point[:, [1, 0]] * [1., -1.]
    neighbors = ((xy[:, None] - xy) ** 2).sum(axis=2) <= NEAR ** 2
    n = int(neighbors.sum(axis=1).max())
    lookup = np.full((len(xy), n), len(xy), dtype=int)
    for k, row in enumerate(neighbors):
        key = np.flatnonzero(row)
        lookup[k, :len(key)] = key
    rings = (radius >= 240. - 1e-6) & (radius <= 360. + 1e-6)
    assert rings.sum() == 72 and len(disk) == 197
    return disk, rings, xy, permutes, lookup


def local_max(view, lookup):
    strip = np.pad(view, ((0, 0), (0, 1)), constant_values=-np.inf)
    return strip[:, lookup].max(axis=-1)


def measure_site(profiles, offsets):
    """The first two histories choose the site, the next two test it."""
    assert profiles.ndim == 3 and profiles.shape[0] == 5
    disk, ring, xy, rotations, lookup = layout(offsets)
    timely = np.isfinite(profiles).all(axis=0)
    inside = timely[:, disk]
    common = np.logical_and.reduce([inside[:, mode] for mode in rotations])
    ring_valid = timely[:, ring]
    ready = ((common.mean(axis=1) >= .90) & (ring_valid.mean(axis=1) >= .90) & common[:, 0])
    outputs = {name: np.full(len(ready), np.nan, dtype=np.float32) for name in
               (*NAMES, "site_separation_m", "raw_two_db", "raw_repeat_db", "raw_rotation_db",
                "raw_current_gate")}
    outputs["ready"] = ready
    if not ready.any():
        return outputs

    real = profiles[:, ready, :]
    b = np.nanmedian(np.where(ring_valid[ready][None], real[:, :, ring], np.nan), axis=-1)
    grid = np.where(common[ready][None], real[:, :, disk] - b[:, :, None], -np.inf)
    now = local_max(grid[4], lookup)
    current_peak = np.max(now, axis=1)
    reindex = np.arange(len(current_peak))
    actual = np.stack([local_max(v, lookup) for v in grid[:4]])
    rotated = np.stack([local_max(v[:, perm], lookup) for v, perm in zip(grid[:4], rotations, strict=True)])

    def quantify(values):
        discover = np.where(common[ready], np.minimum(values[0], values[1]), -np.inf)
        anchor = discover.argmax(axis=1)
        first = discover[reindex, anchor]
        verified = np.minimum(first, np.min(values[2:, reindex, anchor], axis=0))
        gate = np.clip(1. - (current_peak - now[reindex, anchor]) / SEPARATION, 0., 1.)
        return anchor, first, verified, gate

    anchor, first, strength, gate = quantify(actual)
    fake, _, fake_strength, fake_gate = quantify(rotated)
    for name, signal, current in zip(NAMES, (first, strength, fake_strength), (gate, gate, fake_gate), strict=True):
        outputs[name][ready] = np.clip((signal - CONTRAST) / CONTRAST, 0., 1.) * current
    outputs["site_separation_m"][ready] = np.linalg.norm(xy[anchor] - xy[fake], axis=1)
    for label, array in (("raw_two_db", first), ("raw_repeat_db", strength), ("raw_rotation_db", fake_strength),
                         ("raw_current_gate", gate)):
        outputs[label][ready] = array
    return outputs
