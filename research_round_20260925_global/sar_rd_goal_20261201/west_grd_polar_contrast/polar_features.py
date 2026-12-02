"""Same-position and reflection-matched dual-polarization GRD measurements."""

import numpy as np

DISK_M = 160.
RING_M = (240., 360.)
LOCAL_M = 60.
MIN_SUPPORT = .90
BRIGHT_DB = 6.
EPS = 1e-6

MARGINAL_FIELDS = ("vh_peak_db", "vv_peak_db", "vh_background_db", "vv_background_db",
                   "vh_center_db", "vv_center_db")
PAIR_FIELDS = ("vv_minus_vh_at_vh_peak_db", "vv_minus_vh_at_vv_peak_db", "min_peak_db",
               "local_r", "local_overlap")
MIRROR_FIELDS = tuple(name + "_mirror" for name in PAIR_FIELDS)
DIAGNOSTIC_FIELDS = ("vh_peak_mirror_separation_m", "vv_peak_mirror_separation_m",
                     "vh_bright_cells", "vv_bright_cells")


def _layout(offsets):
    radius = np.linalg.norm(offsets, axis=1)
    inner = np.flatnonzero(radius <= DISK_M + EPS)
    ring = (RING_M[0] - EPS <= radius) & (radius <= RING_M[1] + EPS)
    if not len(inner) or not ring.any():
        raise ValueError("Expected a 160 m disk and a 240-360 m background ring")
    order = np.lexsort((offsets[inner, 0], offsets[inner, 1], radius[inner]))
    inner = inner[order]
    sites = offsets[inner]
    key = {tuple(p): i for i, p in enumerate(np.round(sites, 6))}
    if len(key) != len(inner) or (0., 0.) not in key:
        raise ValueError("The disk must include a unique candidate center and no duplicate offsets")
    try:
        mirror = np.array([key[tuple(p)] for p in np.round(-sites, 6)])
    except KeyError as failure:
        raise ValueError("Each disk offset must have a reflection partner") from failure
    local = radius[inner] <= LOCAL_M + EPS
    return inner, ring, mirror, local, key[0., 0.], radius[inner]


def _local_features(vv, vh, support):
    counts = support.sum(axis=1, keepdims=True)
    x, y = np.where(support, vv, 0.), np.where(support, vh, 0.)
    x = np.where(support, x - x.sum(axis=1, keepdims=True) / counts, 0.)
    y = np.where(support, y - y.sum(axis=1, keepdims=True) / counts, 0.)
    length = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    cor = np.divide((x * y).sum(axis=1), length, out=np.zeros(len(x)), where=length > 0.)
    vv_bright, vh_bright = support & (vv >= BRIGHT_DB), support & (vh >= BRIGHT_DB)
    union = (vv_bright | vh_bright).sum(axis=1)
    overlap = np.divide((vv_bright & vh_bright).sum(axis=1), union, out=np.zeros(len(x)), where=union > 0)
    return np.clip(cor, -1., 1.), overlap


def _measure_pair(vv, vh, disk, local, vv_peak, vh_peak):
    rows = np.arange(len(vv))
    at_vh = vv[rows, vh_peak] - vh[rows, vh_peak]
    at_vv = vv[rows, vv_peak] - vh[rows, vv_peak]
    joint = np.where(disk, np.minimum(vv, vh), -np.inf).max(axis=1)
    r, overlap = _local_features(vv[:, local], vh[:, local], disk[:, local])
    return at_vh, at_vv, joint, r, overlap


def paired(vv, vh, offsets, *, ctrl=False):
    """Calculate candidate-level, background-relative dB features from aligned images.

    Both input channels contain log power in dB, shape (candidate, offset), with
    easting/northing offsets in meters. Their background medians use the same
    physical ring cells. VV minus VH differences subtract each channel's own
    ring median and describe relative contrast, not an absolute sigma ratio.

    Disk support is paired under a 180 degree reflection. With ctrl enabled,
    the same measured VV samples are permuted inside the same window while VH
    samples and marginal values stay fixed. Offsets for VV peak statistics move
    with the VV peak in the control. A centered peak is unchanged by reflection.
    """
    vv = np.asarray(vv, dtype=np.float64)
    vh = np.asarray(vh, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64)
    if (vv.ndim != 2 or vh.shape != vv.shape or offsets.shape != (vv.shape[1], 2)
            or not np.isfinite(offsets).all()):
        raise ValueError("Expected matching VV and VH arrays of shape (candidate, offset) and finite (offset, 2)")

    inner, ring, mirror, local, center, radius = _layout(offsets)
    common = np.isfinite(vv) & np.isfinite(vh)
    disk = common[:, inner]
    disk &= disk[:, mirror]
    ring_mask = common[:, ring]
    disk_fraction = disk.mean(axis=1)
    ring_fraction = ring_mask.mean(axis=1)
    local_fraction = disk[:, local].mean(axis=1)
    ready = ((disk_fraction >= MIN_SUPPORT) & (ring_fraction >= MIN_SUPPORT)
             & (local_fraction >= MIN_SUPPORT) & disk[:, center])

    fields = (*MARGINAL_FIELDS, *PAIR_FIELDS, *DIAGNOSTIC_FIELDS, *(MIRROR_FIELDS if ctrl else ()))
    result = {key: np.full(len(vv), np.nan) for key in fields}
    result.update(ready=ready, disk_fraction=disk_fraction, ring_fraction=ring_fraction,
                  local_fraction=local_fraction)
    use = np.flatnonzero(ready)
    if not len(use):
        return result

    ring_valid = ring_mask[use]
    vv_bg = np.nanmedian(np.where(ring_valid, vv[use][:, ring], np.nan), axis=1)
    vh_bg = np.nanmedian(np.where(ring_valid, vh[use][:, ring], np.nan), axis=1)
    vv_db = vv[use][:, inner] - vv_bg[:, None]
    vh_db = vh[use][:, inner] - vh_bg[:, None]
    support = disk[use]
    vv_peak = np.where(support, vv_db, -np.inf).argmax(axis=1)
    vh_peak = np.where(support, vh_db, -np.inf).argmax(axis=1)
    indices = np.arange(len(use))
    margin = (vh_db[indices, vh_peak], vv_db[indices, vv_peak], vh_bg, vv_bg,
              vh_db[:, center], vv_db[:, center])
    diagnostic = (2. * radius[vh_peak], 2. * radius[vv_peak],
                  ((vh_db >= BRIGHT_DB) & support).sum(axis=1),
                  ((vv_db >= BRIGHT_DB) & support).sum(axis=1))
    values = (*margin, *_measure_pair(vv_db, vh_db, support, local, vv_peak, vh_peak), *diagnostic)
    if ctrl:
        values += _measure_pair(vv_db[:, mirror], vh_db, support, local, mirror[vv_peak], vh_peak)
    for key, v in zip(fields, values, strict=True):
        result[key][use] = v
    return result
