"""Measure matched known-direction and rotated neighborhoods on the ordinary 20 m grid."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_object_identity_factorization"))
from inputs import audit

GRID_METRES = 20.
RADIUS_PIXELS = 10
MIN_COMMON = 16
DISK = np.array([(r, c) for r in range(-RADIUS_PIXELS, RADIUS_PIXELS + 1)
                 for c in range(-RADIUS_PIXELS, RADIUS_PIXELS + 1)
                 if r * r + c * c <= RADIUS_PIXELS**2], dtype=int)


def parent_centers(cells, en):
    east, north = en.T
    primary = np.column_stack([-north, east])
    control = np.column_stack([-east, -north])
    step = np.rint(np.stack([primary, control], axis=1) / GRID_METRES).astype(int)
    return cells[:, None, None, :] + step[:, :, None, :] * np.array([1, -1])[None, None, :, None]


def describe(field, measured, center):
    assert field.shape == measured.shape and measured.dtype == bool
    assert field.ndim == 4 and field.shape[1:3] == (2, 2)
    common = measured.all(axis=1)
    count = common.sum(axis=-1)
    available = count >= MIN_COMMON
    ready = available.any(axis=1)
    use = common & available[:, :, None]
    field = field[ready]
    use = use[ready]
    anchor = center[ready]
    replicated = np.broadcast_to(use[:, None, :, :], field.shape)
    group = np.where(replicated, field, -np.inf).reshape(len(field), 2, field.shape[-1] * 2)
    upper = np.partition(group, group.shape[-1] - 5, axis=-1)[..., -5:].mean(axis=-1)
    over = (replicated & (field > anchor[:, None, None, None])).sum(axis=(-1, -2))
    contrasts = np.stack([upper - anchor[:, None], over / use.sum(axis=(-1, -2))[:, None]], axis=-1)
    out = np.zeros((len(center), 2, 2), dtype=np.float32)
    out[ready] = contrasts
    assert np.isfinite(out).all()
    return out, ready, count



class TileSampler:
    def __init__(self, directory):
        self.directory = directory
        self.files = set(audit.read(directory / "grid.json")["files"])

    def read(self, centers, displacements, band):
        assert band in ("rd", "focused")
        initial_shape = centers.shape[:-1]
        points = centers.reshape(-1, 2)
        values = np.zeros((len(points), len(displacements)), dtype=np.float32)
        observed = np.zeros(values.shape, dtype=bool)
        owners, flat = np.unique(points // 512 * 512, axis=0, return_inverse=True)
        idx = np.argsort(flat, kind="stable")
        begins = np.r_[0, np.cumsum(np.bincount(flat))]
        for group, (r, c) in enumerate(owners):
            name = f"{r}_{c}.npz"
            if name not in self.files:
                continue
            with np.load(audit.ordinary(self.directory / name), allow_pickle=False) as tile:
                matrix, domain, origin, core = (tile[k] for k in (band, "domain", "offset", "core"))
            select = idx[begins[group]:begins[group + 1]]
            base = points[select] - origin
            inside_core = np.all((base >= core[:2]) & (base < core[:2] + core[2:]), axis=1)
            if not inside_core.any():
                continue
            select = select[inside_core]
            cell = base[inside_core, None, :] + displacements[None, :, :]
            size = np.array(matrix.shape)
            pixel = np.minimum(np.maximum(cell, 0), size - 1)
            row, col = pixel[..., 0], pixel[..., 1]
            valid = (pixel == cell).all(axis=-1) & domain[row, col]
            observed[select] = valid
            values[select] = np.where(valid, matrix[row, col], 0.)
        shape = (*initial_shape, len(displacements))
        return values.reshape(shape), observed.reshape(shape)


def measure(calls, valid_geometry, en, mosaic, band):
    n = len(calls)
    assert valid_geometry.shape == (n,) and valid_geometry.dtype == bool and en.shape == (n, 2)
    coords = calls[:, 1:].astype(int)
    np.testing.assert_array_equal(calls[:, 1:], coords)
    centers, center_mask = mosaic.read(coords, np.array([[0, 0]]), band)
    assert center_mask.all(), "A registered search center is missing from the original measured grid"
    rows = np.flatnonzero(valid_geometry)
    points = parent_centers(coords[rows], en[rows])
    values, mask = mosaic.read(points, DISK, band)
    common, support, count = describe(values, mask, centers[rows, 0])
    both = np.zeros((n, 2, 2), dtype=np.float32)
    both[rows] = common
    ready = np.zeros(n, dtype=bool)
    ready[rows] = support
    counts = np.zeros((n, 2), dtype=np.int16)
    counts[rows] = count
    main, ortho = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    parent_support = (mask.sum(axis=-1) >= MIN_COMMON).any(axis=-1)
    main[rows], ortho[rows] = parent_support.T
    return both, ready, counts, main, ortho


def features(data, day):
    directory = data / HERE.name
    source = directory / f"{day}_geometry.npz"
    bank = "ossdd_dense_detector" if day in ("20200719", "20200724") else "dense_later_replay"
    mosaic = TileSampler(data / bank / day)
    arrays = {}
    with np.load(audit.ordinary(source), allow_pickle=False) as native:
        scopes = tuple(k[:-6] for k in native.files if k.endswith("_calls"))
        for scope in scopes:
            calls, yes, en = (native[f"{scope}_{k}"] for k in ("calls", "geom", "offset_en"))
            both, ready, coverage, along, rotated = measure(calls, yes, en, mosaic, "rd")
            arrays.update({scope + "_" + key: data for key, data in
                           (("calls", calls), ("features", both), ("common", ready),
                            ("support", coverage), ("geom", yes), ("along", along), ("rotated", rotated))})
            print(day, scope, len(calls), int(yes.sum()), int(along.sum()), int(rotated.sum()),
                  int(ready.sum()), flush=True)
    target = directory / f"{day}_measurements.npz"
    pending = target.with_suffix(".part")
    with pending.open("wb") as output:
        np.savez_compressed(output, **arrays)
    with np.load(pending, allow_pickle=False) as check:
        for key, array in arrays.items():
            np.testing.assert_array_equal(check[key], array)
    pending.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("days", nargs="+")
    a = parser.parse_args()
    for day in a.days:
        features(a.data, day)
