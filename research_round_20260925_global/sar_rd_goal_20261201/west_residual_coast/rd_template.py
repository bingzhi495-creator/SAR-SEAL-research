"""Measure whether an externally mapped shore edge explains a local RD response."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC))
from west_azimuth_ambiguity.sample import TileSampler, audit

RADIUS = 9
R, X = np.mgrid[-RADIUS:RADIUS + 1, -RADIUS:RADIUS + 1]
Y = -R
SQUARE = X * X + Y * Y
ANNULUS = (SQUARE > 9) & (SQUARE <= 81)
INNER = ANNULUS & (SQUARE <= 36)
OUTER = ANNULUS & ~INNER
GRID = np.column_stack([R.ravel(), X.ravel()])
MAP_SCALE = 60.


def fit_line(values, templates, mask):
    total = np.maximum(mask.sum(axis=-1), 1)
    average = (values * mask).sum(axis=-1) / total
    x0 = (templates * mask[:, None]).sum(axis=-1) / total[:, None]
    diff = templates - x0[:, :, None]
    cov = (diff * (values - average[:, None])[:, None] * mask[:, None]).sum(axis=-1)
    var = (diff**2 * mask[:, None]).sum(axis=-1)
    slope = np.maximum(cov / np.maximum(var, 1e-10), 0.)
    return average, x0, slope


def model_value(average, x0, slope, field):
    return average[:, None, None] + slope[:, :, None] * (field - x0[:, :, None])


def fit_templates(values, observed, signed, offset):
    assert values.shape == observed.shape == (len(signed), 19, 19)
    assert observed.dtype == bool and offset.shape == (len(signed), 2)
    values = np.where(observed, values, 0.).astype(float)
    assert np.isfinite(values).all()
    common = observed.copy()
    for a in (1, 2, 3):
        common &= np.rot90(observed, a, axes=(1, 2))
    out_masks = [(common & x).reshape(len(values), 361) for x in (INNER, OUTER)]
    count = np.column_stack([m.sum(axis=1) for m in out_masks])
    distance = np.linalg.norm(offset, axis=1)
    admissible = (np.isfinite(signed) & np.isfinite(distance) & (distance > .01) &
                  (abs(signed) <= 180.) & (count.min(axis=1) >= 12) & observed[:, RADIUS, RADIUS])
    gain = np.zeros((len(values), 2))
    penalty = np.zeros_like(gain)
    central_rise = np.zeros_like(gain)
    if not admissible.any():
        return dict(ready=admissible, gain=gain, penalty=penalty, central_rise=central_rise, counts=count)
    d = signed[admissible]
    direction = np.where(d < 0, -1., 1.)[:, None] * offset[admissible] / distance[admissible, None]
    perpendicular = np.column_stack((-direction[:, 1], direction[:, 0]))
    coef = np.stack([direction, perpendicular], axis=1)
    coords = 20. * np.stack((X.ravel(), Y.ravel()))
    shape = expit((coef @ coords - d[:, None, None]) / MAP_SCALE)
    masks = [m[admissible] for m in out_masks]
    patch = values[admissible].reshape(-1, 361)
    baseline_error = np.zeros(len(patch))
    fitted_error = np.zeros((len(patch), 2))
    for train, test in ((masks[0], masks[1]), (masks[1], masks[0])):
        avg, x0, slope = fit_line(patch, shape, train)
        prediction = model_value(avg, x0, slope, shape)
        baseline_error += (((patch - avg[:, None]) ** 2) * test).sum(1)
        fitted_error += (((patch[:, None] - prediction) ** 2) * test[:, None]).sum(-1)
    score = 1. - fitted_error / np.maximum(baseline_error[:, None], 1e-8)
    score[baseline_error <= 1e-8] = 0.
    avg, x0, slope = fit_line(patch, shape, masks[0] | masks[1])
    middle = shape[:, :, RADIUS * 19 + RADIUS:RADIUS * 19 + RADIUS + 1]
    central = model_value(avg, x0, slope, middle)[:, :, 0]
    rise = central - avg[:, None]
    center_value = values[admissible, RADIUS, RADIUS]
    own_excess = np.maximum(0., center_value[:, None] - central)
    penalty[admissible] = np.clip(score, 0., 1.) * np.clip(rise / 1.5, 0., 1.) / (1. + own_excess)
    central_rise[admissible] = rise
    gain[admissible] = score
    return dict(ready=admissible, gain=gain, penalty=penalty, central_rise=central_rise, counts=count)


def run(data, day):
    folder = data / HERE.name
    source = folder / f"{day}_coast.npz"
    tiles = "ossdd_dense_detector" if day in ("20200719", "20200724") else "dense_later_replay"
    sampler = TileSampler(data / tiles / day)
    out = {}
    with np.load(audit.ordinary(source), allow_pickle=False) as z:
        ranges = [k[:-6] for k in z.files if k.endswith("_calls")]
        for scope in ranges:
            calls, d, direction = [z[f"{scope}_{key}"] for key in ("calls", "gshhg_signed_m", "gshhg_offset_en")]
            n = len(calls)
            take = np.isfinite(d) & (abs(d) <= 180.)
            values, mask = sampler.read(calls[take, 1:].astype(int), GRID, "rd")
            shape = values.reshape(-1, 19, 19)
            timings = fit_templates(shape, mask.reshape(shape.shape), d[take], direction[take])
            out[f"{scope}_calls"] = calls
            for key, arr in timings.items():
                extended = np.zeros((n, *arr.shape[1:]), dtype=arr.dtype)
                extended[take] = arr
                out[f"{scope}_{key}"] = extended
            print(day, scope, "near", int(take.sum()), "common", int(timings["ready"].sum()), flush=True)
    dest = folder / f"{day}_rd_template.npz"
    temporary = dest.with_suffix(".part")
    with temporary.open("wb") as f:
        np.savez_compressed(f, **out)
    with np.load(temporary, allow_pickle=False) as archive:
        for key, array in out.items():
            np.testing.assert_array_equal(archive[key], array)
    temporary.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("days", nargs="+")
    a = p.parse_args()
    for day in a.days:
        run(a.data, day)
