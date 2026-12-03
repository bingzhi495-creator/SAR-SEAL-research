"""Hold out image cells from a measured focused-to-RD point-response prediction."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import brentq


STEP_M = 10.
HALF_PATCH = 36
RADIAL_TEST_M = 100.
OFFSETS_M = np.arange(-220., 221., STEP_M)
POS = np.indices((2 * HALF_PATCH + 1,) * 2, dtype=float) - HALF_PATCH
RADII = STEP_M * np.linalg.norm(POS, axis=0)
ANALYSIS = RADII <= RADIAL_TEST_M
QUIET_REFERENCE = (RADII >= 150) & (RADII <= 200)
CHECKER = np.mod(POS.sum(axis=0), 2)
ARMS = ("observed_axis", "rotated_axis", "unblurred")


def hann_power(q):
    response = np.sinc(q) + .5 * (np.sinc(q - 1) + np.sinc(q + 1))
    return response**2


HANN_HALF = brentq(lambda q: hann_power(q) - .5, 0., 1.)


def blur(image, mask, axis, width):
    weights = hann_power(2 * HANN_HALF * OFFSETS_M / width)
    weights /= weights.sum()
    grid = POS[:, ANALYSIS] + HALF_PATCH
    offsets = (axis[:, None] * OFFSETS_M[None, :] / STEP_M)[:, :, None]
    coordinates = grid[:, None, :] + offsets
    support = map_coordinates(mask.astype(float), coordinates, order=1, mode="constant", cval=0., prefilter=False)
    signal = map_coordinates(image, coordinates, order=1, mode="constant", cval=0., prefilter=False)
    covered = weights @ support
    vector = np.divide(weights @ signal, covered, out=np.zeros_like(covered), where=covered > 0.)
    return vector, covered


def residual(s, y, test, train, radius):
    """Fit intercept and nonnegative gain to alternate cells, then predict held-out cells."""
    v, w = s[train], y[train]
    q = np.mean((v - v.mean())**2)
    gain = max(0., np.mean((v - v.mean()) * (w - w.mean())) / q) if q > 1.e-12 else 0.
    base = w.mean()
    pred = base + gain * (s[test] - v.mean())
    err = (y[test] - pred)**2
    null = (y[test] - base)**2
    ring = radius[test] >= 55.
    return np.array([err.sum(), null.sum(), err[ring].sum(), null[ring].sum()]), gain


def measure(patch, axis, width):
    """Condition the spatial-shape comparison on the same measured cells and power baseline."""
    mask = patch[:, :, 0] > 0
    fitted_ring = mask & QUIET_REFERENCE
    if fitted_ring.sum() < .75 * QUIET_REFERENCE.sum():
        return None
    raw = patch[:, :, 1:3].astype(float)
    baseline = np.median(raw[fitted_ring], axis=0)
    excess = np.clip(np.exp2(np.clip((raw - baseline) / (10 * np.log10(2)), -8, 22)) - 1, 0, None)
    excess[~mask] = 0.
    rd, focused = np.moveaxis(excess, -1, 0)
    rotated = np.array([-axis[1], axis[0]])
    primary, actual_support = blur(focused, mask, axis, width)
    control, shifted_support = blur(focused, mask, rotated, width)
    observed = mask[ANALYSIS]
    common = observed & (actual_support >= .95) & (shifted_support >= .95)
    folds = [common & (CHECKER[ANALYSIS] == z) for z in range(2)]
    if min(k.sum() for k in folds) < 65 or any((k & (RADII[ANALYSIS] >= 55.)).sum() < 35 for k in folds):
        return None
    signal = rd[ANALYSIS]
    if np.var(signal[common]) <= 1.e-12:
        return None
    predictions = {}
    for name, arm in zip(ARMS, (primary, control, focused[ANALYSIS]), strict=True):
        out = [residual(arm, signal, folds[k], folds[1-k], RADII[ANALYSIS]) for k in range(2)]
        ee, nn, ree, rnn = out[0][0] + out[1][0]
        predictions[name] = [1 - ee / nn, 1 - ree / rnn if rnn > 1.e-12 else np.nan]
    contrast = np.max(raw[ANALYSIS][common], axis=0) - baseline
    return predictions, contrast, int(common.sum())
