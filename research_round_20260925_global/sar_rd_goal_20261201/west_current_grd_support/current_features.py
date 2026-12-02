"""Single-pass GRD measurements on the registered disk and background ring."""

import numpy as np
from scipy.ndimage import label

CELL_M = 20.
DISK_M = 160.
RING_M = (240., 360.)
MIN_SUPPORT = .90
BRIGHT_DB = 6.
LOCAL_M = 40.
SHIFT_M = 100.
EPS = 1e-6
BASE_FEATURES = ("peak_db", "center_db", "background_iqr_db")
SHAPE_FEATURES = ("peak_distance_m", "island_cells", "island_fraction", "compactness")
LOCAL_FEATURES = ("peak_db", "center_db", "island_fraction", "compactness")
WINDOWS = ("local", "east", "west")


def _grid(radius_m):
    axis = np.arange(-radius_m, radius_m + CELL_M, CELL_M)
    x, y = np.meshgrid(axis, axis)
    points = np.column_stack((x.ravel(), y.ravel()))
    distance = np.linalg.norm(points, axis=1)
    inside = np.flatnonzero(distance <= radius_m)
    inside = inside[np.argsort(distance[inside], kind="stable")]
    return points[inside], distance[inside], inside, len(axis)


def _island(contrast, peak, distance, indices, side, radius_m):
    bright = contrast >= BRIGHT_DB
    if not bright[peak]:
        return 0, 0., 0.
    grid = np.zeros(side * side, dtype=bool)
    grid[indices] = bright
    ids = label(grid.reshape(side, side))[0].ravel()[indices]
    attached = ids == ids[peak]
    power = 10. ** ((contrast[attached] - contrast[peak]) / 10.)
    peak_neighbors = distance[attached] <= radius_m
    return int(attached.sum()), attached.sum() / bright.sum(), power[peak_neighbors].sum() / power.sum()


def _measure_locations(data, sample_at, selected, median, result):
    points, _, indices, side = _grid(LOCAL_M)
    shifts = ((0., 0.), (SHIFT_M, 0.), (-SHIFT_M, 0.))
    use = [[sample_at[tuple(p)] for p in points + shift] for shift in shifts]
    values = data[selected][:, use]
    common = np.isfinite(values).all(axis=1)
    fraction = common.mean(axis=1)
    accepted = (fraction >= MIN_SUPPORT) & common[:, 0]
    result["pair_fraction"][selected] = fraction
    result["pair_ready"][selected] = accepted
    if not accepted.any():
        return

    eligible = selected[accepted]
    contrasts = np.where(common[accepted, None, :], values[accepted] - median[accepted, None, None], -np.inf)
    for name, contrast in zip(WINDOWS, contrasts.transpose(1, 0, 2), strict=True):
        peaks = contrast.argmax(axis=1)
        result[f"{name}_peak_db"][eligible] = contrast[np.arange(len(eligible)), peaks]
        result[f"{name}_center_db"][eligible] = contrast[:, 0]
        for row, values, peak in zip(eligible, contrast, peaks, strict=True):
            distance = np.linalg.norm(points - points[peak], axis=1)
            _, fraction, compactness = _island(values, peak, distance, indices, side, CELL_M)
            result[f"{name}_island_fraction"][row] = fraction
            result[f"{name}_compactness"][row] = compactness


def measure_current(power, offsets):
    """Measure only current-pass log power in dB, shaped (candidates, offsets).

    Offsets are (easting, northing) in metres. The input uses the same dB
    convention as GRD.points. Unsupported score features are NaN.
    """
    data = np.asarray(power, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    if (data.ndim != 2 or offsets.shape != (data.shape[1], 2)
            or not np.isfinite(offsets).all()):
        raise ValueError("Expected power (candidates, offsets) and finite offsets (offsets, 2)")
    radius = np.linalg.norm(offsets, axis=1)
    ring = (RING_M[0] - EPS <= radius) & (radius <= RING_M[1] + EPS)
    if not ring.any():
        raise ValueError("Expected a 240-360 m background ring")
    sample_at = {tuple(p): i for i, p in enumerate(np.round(offsets, 6))}
    if len(sample_at) != len(offsets):
        raise ValueError("Offsets must be unique")
    core, distance, indices, side = _grid(DISK_M)
    try:
        inside = [sample_at[tuple(p)] for p in core]
    except KeyError as failure:
        raise ValueError("Expected every site on the 20 m grid inside the 160 m disk") from failure
    core_input = data[:, inside]
    ring_input = data[:, ring]
    core_valid = np.isfinite(core_input)
    ring_valid = np.isfinite(ring_input)
    disk_fraction = core_valid.mean(axis=1)
    ring_fraction = ring_valid.mean(axis=1)
    ready = ((disk_fraction >= MIN_SUPPORT) & (ring_fraction >= MIN_SUPPORT) & core_valid[:, 0])
    loc_features = [f"{window}_{name}" for window in WINDOWS for name in LOCAL_FEATURES]
    result = {key: np.full(len(data), np.nan) for key in (*BASE_FEATURES, *SHAPE_FEATURES, *loc_features)}
    result.update(ready=ready, disk_fraction=disk_fraction, ring_fraction=ring_fraction,
                  pair_ready=np.zeros(len(data), dtype=bool), pair_fraction=np.full(len(data), np.nan))
    selected = np.flatnonzero(ready)
    if not len(selected):
        return result

    ring_valid_data = np.where(ring_valid[selected], ring_input[selected], np.nan)
    q25, median, q75 = np.nanpercentile(ring_valid_data, (25, 50, 75), axis=1)
    contrast = np.where(core_valid[selected], core_input[selected] - median[:, None], -np.inf)
    peak = contrast.argmax(axis=1)
    result["peak_db"][selected] = contrast[np.arange(len(selected)), peak]
    result["center_db"][selected] = contrast[:, 0]
    result["background_iqr_db"][selected] = q75 - q25
    result["peak_distance_m"][selected] = distance[peak]
    for row, values, tip in zip(selected, contrast, peak, strict=True):
        separation = np.linalg.norm(core - core[tip], axis=1)
        shape = _island(values, tip, separation, indices, side, 60.)
        for name, item in zip(SHAPE_FEATURES[1:], shape, strict=True):
            result[name][row] = item
    _measure_locations(data, sample_at, selected, median, result)
    return result
