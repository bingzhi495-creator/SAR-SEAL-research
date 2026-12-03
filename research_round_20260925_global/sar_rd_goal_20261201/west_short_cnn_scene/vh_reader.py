"""Read a centered native VH crop wherever the registered West proposal is measurable."""
from pathlib import Path
import re
import sys
from xml.etree import ElementTree

import numpy as np
from scipy.fft import fft, fftshift
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path[:0] = [str(PUBLIC / name) for name in ("west_short_vh_support", "west_seed_consensus")]
from short_support import BASE, DATES, window_parts
from early_reference import SCENE_FILES, inverse_utm, read, recover_grid, utm


def rd_window(samples):
    """Apply the ordinary teacher-crop transform to [N, pulse, slant] complex input."""
    shape = samples.shape
    valid = np.isfinite(samples).all(axis=(1, 2)) & np.any(samples[:, 1:-1, :] != 0, axis=(1, 2))
    output = np.full(shape, np.nan, dtype=np.float32)
    if valid.any():
        tapered = samples[valid].astype(np.complex128) * np.hanning(shape[1])[None, :, None]
        power = np.square(np.abs(fftshift(fft(tapered, axis=1, norm="ortho"), axes=1)))
        reference = power.mean(axis=(1, 2), dtype=np.float64, keepdims=True)
        assert np.isfinite(reference).all() and (reference > 0).all()
        db = 10.0 * np.log10(np.maximum(power / reference, 1e-12))
        output[valid] = np.clip(db, -24.0, 24.0) / 24.0
    return output, valid


def ground_positions(r, project, data, day, points):
    """Recover the same West grid using only geometry and ordinary candidate anchors."""
    if day in SCENE_FILES:
        product = read(project / SCENE_FILES[day])["product"]
        grid = recover_grid(project, data, day, product)
        origin, zone = grid.origin, grid.zone
    else:
        origin = r.engine.audit.origin(data, day, r.engine.original(data, day, "full"))
        zone = 31
    world = r.engine.audit.points(np.c_[np.zeros(len(points)), points], origin)
    lat, lon = inverse_utm(world, zone).T
    return world, lon, lat, zone


def observe(r, project, data, day, positions, pulses, columns, collect):
    project, data = Path(project), Path(data)
    if day not in DATES:
        raise ValueError("Expected one of the four ordinary West acquisitions")
    if pulses < 4 or pulses % 2 or columns < 1 or not columns % 2:
        raise ValueError("Expected an even pulse count of at least four and odd slant column count")
    if not len(positions):
        return np.empty((0, pulses, columns), np.float32) if collect else np.empty(0, bool)
    xy, lon, lat, zone = ground_positions(r, project, data, day, positions)
    tree = cKDTree(xy)
    radar = r.native.radar
    pattern = re.compile(radar.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    margin = np.full(len(positions), -np.inf)
    output = np.full((len(positions), pulses, columns), np.nan, np.float32) if collect else None
    half = columns // 2

    for path in sorted(BASE.source_dir(project, day).glob("*-vh-*-VD_*_rescaled.npy")):
        key = pattern.fullmatch(path.name)
        assert key is not None
        meta = ElementTree.parse(path.with_name(f"DB_OPENSAR_VD_{key[7]}.xml")).getroot()
        assert meta.findtext("SARData/SARProduct").split("_")[5][:8] == day
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        assert raw.ndim == 2 and raw.shape[1] == 512 and raw.dtype == np.complex64
        parameters = radar.sensor_parameters(meta, radar.SAFE[1], len(raw))
        geo = parameters[0]
        corners = utm(geo.longitudes, geo.latitudes, zone)
        middle = corners.mean(axis=0)
        radius = np.linalg.norm(corners - middle, axis=1).max() + 100
        ids = np.asarray(tree.query_ball_point(middle, radius), dtype=int)
        if not len(ids):
            continue
        row, col = radar.inverse_bilinear(geo, lat[ids], lon[ids])
        inside = (row >= 0) & (row <= 511) & (col >= 0) & (col <= 511)
        ids, row, col = ids[inside], row[inside], col[inside]
        if not len(ids):
            continue
        center = np.rint(geo.pulse(row) + .5).astype(int)
        x = np.rint(radar.phase_coordinates(parameters, center - .5, row, col)[0]).astype(int)
        valid = geo.valid(center, x)
        ids, row, center, x = ids[valid], row[valid], center[valid], x[valid]
        tt, xx, _, _, present = window_parts(geo, center, x, pulses, columns)
        room = np.minimum.reduce((row, 511-row, center-pulses//2, len(raw)-center-pulses//2,
                                  x-half, 511-half-x))
        take = np.flatnonzero(present & (room > margin[ids]))
        for start in range(0, len(take), 32):
            target = take[start:start+32]
            crop = raw[tt[target, :, None], xx[target, None, :]]
            if collect:
                power, valid = rd_window(crop)
                output[ids[target[valid]]] = power[valid]
            else:
                valid = np.isfinite(crop).all(axis=(1, 2)) & np.any(crop[:, 1:-1] != 0, axis=(1, 2))
            margin[ids[target[valid]]] = room[target[valid]]
    return output if collect else np.isfinite(margin)


def select_positions(positions, indices):
    positions = np.asarray(positions)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions must contain two columns (row, column)")
    if indices is not None:
        indices = np.asarray(indices)
        if indices.ndim != 1 or indices.dtype.kind not in "biu":
            raise ValueError("indices must be a one-dimensional integer or Boolean array")
        positions = positions[indices]
    if not np.isfinite(positions).all():
        raise ValueError("positions must be finite")
    return positions


def measure(r, project, data, day, positions, *, pulses=64, columns=17, indices=None):
    """Return in-memory shape (N, pulses, columns) or the same shape for selected rows."""
    return observe(r, project, data, day, select_positions(positions, indices), pulses, columns, True)


def support_only(r, project, data, day, positions, *, pulses=64, columns=17, indices=None):
    """Run the identical geometry and signal admission without storing a cube or computing FFTs."""
    return observe(r, project, data, day, select_positions(positions, indices), pulses, columns, False)
