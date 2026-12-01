"""Dimensionless dual-power summaries on one fixed physical grid, for point observations and blind box centres."""
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


FIELDS = [p + "_" + s for p in ("vv", "vh") for s in ("median_db_contrast", "tail_db_contrast", "top_decile_power")] + [
    "db_correlation", "bright_decile_jaccard"]
X, Y = np.meshgrid(np.arange(-320, 321, 20), np.arange(-320, 321, 20))
R = np.hypot(X, Y)
GRID = (R <= 120) | ((R > 180) & (R <= 320))
DX, DY, CORE = X[GRID], Y[GRID], R[GRID] <= 120


def displacement(lat, lon, delta_lat, delta_lon):
    """Local WGS84 metres east and north; scalar or broadcast arrays of degrees."""
    rad = np.deg2rad(lat)
    denom = 1 - 0.0066943799901413165 * np.sin(rad) ** 2
    east = 6378137 * np.cos(rad) / np.sqrt(denom)
    north = 6378137 * (1 - 0.0066943799901413165) / denom ** 1.5
    return east * np.deg2rad((delta_lon + 180) % 360 - 180), north * np.deg2rad(delta_lat)


def geometry(xml):
    corners = xml.find("ProcessingData/Corner_Coord")
    lat, lon, lines, samples = [np.fromstring(corners.findtext(f), sep=" ") for f in
                                ("Latitude", "Longitude", "SARData_Line", "SARData_Sample")]
    assert np.array_equal(lines - lines[0], [0, 0, 511, 511])
    assert np.array_equal(samples - samples[0], [0, 511, 511, 0])
    east, north = displacement(lat.mean(), lon.mean(), lat - lat.mean(), lon - lon.mean())
    xy = np.column_stack([east, north])
    col = (xy[1] - xy[0] + xy[2] - xy[3]) / 1022.
    row = (xy[3] - xy[0] + xy[2] - xy[1]) / 1022.
    cm, rm = np.linalg.norm(col), np.linalg.norm(row)
    cosine = col @ row / (cm * rm)
    if min(cm, rm) < 1 or max(cm, rm) > 50 or abs(cosine) > .5:
        raise ValueError("Unexpected chart geometry")
    return (cm, rm, cosine), (lat, lon)


def sample(powers, centers, transform):
    col_m, row_m, cosine = transform
    shape = powers[0].shape
    if len(centers) == 0:
        return np.zeros((0, len(FIELDS))), np.zeros(0, bool)
    if any(p.shape != shape or not np.isrealobj(p) or not np.isfinite(p).all() or (p < 0).any() for p in powers):
        raise ValueError("Invalid real power input")
    centers = np.asarray(centers, dtype=float).reshape(-1, 2)
    dr = DY / (row_m * np.sqrt(1 - cosine ** 2))
    dc = (DX - dr * row_m * cosine) / col_m
    coords = np.stack([centers[:, 1, None] + dr, centers[:, 0, None] + dc])
    native = (powers[0] > 0) & (powers[1] > 0)
    sigma = (10 / row_m, 10 / col_m)
    weights = gaussian_filter(native.astype(float), sigma=sigma, mode="constant")
    valid = map_coordinates(weights, coords, order=1, mode="constant") >= .5
    den = np.maximum(weights, 1.e-12)
    sampled = []
    for p in powers:
        smoothed = gaussian_filter(np.where(native, p, 0.).astype(float), sigma=sigma, mode="constant") / den
        v = map_coordinates(smoothed, coords, order=1, mode="constant")
        valid &= v > 0
        sampled.append(v)
    valid_core = valid & CORE
    ok = (valid_core.sum(1) * 2 >= CORE.sum()) & ((valid & ~CORE).sum(1) * 2 >= (~CORE).sum())
    features = np.zeros((len(centers), len(FIELDS)))
    for i in np.flatnonzero(ok):
        values, logs, bright = [], [], []
        for channel in sampled:
            core = np.log10(channel[i, valid_core[i]]) * 10
            ring = np.log10(channel[i, valid[i] & ~CORE]) * 10
            med, q90, q95, q99 = np.percentile(core, [50, 90, 95, 99])
            bg, bg90 = np.percentile(ring, [50, 90])
            capped = np.power(10., np.minimum(core - q99, 0) / 10.)
            n = max(1, int(np.ceil(.1 * len(capped))))
            frac = np.partition(capped, -n)[-n:].sum() / capped.sum()
            values.extend((med - bg, q95 - bg90, frac))
            logs.append(core)
            bright.append(core >= q90)
        corr = 0. if min(a.std() for a in logs) < 1.e-6 else np.corrcoef(*logs)[0, 1]
        features[i] = values + [corr, (bright[0] & bright[1]).sum() / (bright[0] | bright[1]).sum()]
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite local summary")
    return features, ok


def projected(vv, vh):
    powers = []
    for path in (vv, vh):
        a = np.load(path, allow_pickle=False)
        if a.shape != (512, 512) or not np.isrealobj(a) or not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("Invalid power projection amplitudes")
        powers.append(np.square(a, dtype=float))
    return powers


def check():
    rng = np.random.default_rng(43)
    powers = rng.lognormal(size=(2, 97, 97))
    center = [[48, 48], [0, 0]]
    first, a = sample(powers, center, (10, 10, 0))
    changed, b = sample(powers * np.array([13, .013])[:, None, None], center, (10, 10, 0))
    assert a.tolist() == [True, False] and np.array_equal(a, b)
    delta = float(np.abs(first - changed).max())
    assert delta < 1.e-8
    return dict(per_channel_gain_max_feature_difference=delta, full_core_sites=int(CORE.sum()),
                full_ring_sites=int((~CORE).sum()), corner_with_quarter_ring_valid=bool(a[1]))
