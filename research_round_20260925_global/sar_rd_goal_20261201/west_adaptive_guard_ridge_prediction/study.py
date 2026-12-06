"""Cross-fit a Doppler ridge from range flanks to an untouched aperture."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "west_adaptive_complex_robust_location" / "study.py"
ARMS = ("sloped", "flat", "reflected_slope", "quarter_prf")
LIMITS = (.70, .80, .85, .90, .95, .98)
MATCHED = (.80, .90, .95)
SLOPES = np.asarray((0., -.5, .5, -1., 1.))
FREQUENCY = np.arange(128)
FIT = np.r_[np.arange(-14, -5, 2), np.arange(6, 15, 2)]
VERIFY = np.asarray((-5, -3, 3, 5))
CENTER = np.asarray((-1, 0, 1))


def normalized(values):
    scale = values.max(axis=0, keepdims=True)
    return np.divide(values, scale, out=np.zeros_like(values), where=scale > 0)


def trace(values, columns, frequencies):
    """Read equal-width integrated power at possibly fractional FFT indexes."""
    left = np.floor(frequencies).astype(int)
    fraction = frequencies - left
    return (1 - fraction) * values[left % 128, columns + 16] + fraction * values[(left + 1) % 128, columns + 16]


def held(left, right):
    side = normalized(left)
    tracks = FREQUENCY[:, None, None] + SLOPES[None, :, None] * FIT[None, None, :]
    fit = np.median(trace(side, FIT, tracks), axis=-1)
    slope_idx, peak = np.unravel_index(fit.T.argmax(), fit.T.shape)
    slope = SLOPES[slope_idx]
    flat_peak = fit[:, 0].argmax()
    targets = np.array((peak, flat_peak, peak, peak + 32))
    directions = np.array((slope, 0., -slope, slope))
    held_flanks = np.median(trace(normalized(right), VERIFY,
                                  targets[:, None] + directions[:, None] * VERIFY), axis=1)
    central = right[:, CENTER + 16].sum(axis=1)
    highest = central.max()
    held_center = central[targets % 128] / highest if highest > 0 else np.zeros(len(ARMS))
    return np.minimum(held_flanks, held_center)


def measure(wave, *unused):
    if len(wave) == 0:
        return np.empty((0, len(ARMS)), dtype=float)
    half = wave.shape[1] // 2
    split = np.asarray(wave, dtype=np.complex128).reshape(len(wave), 2, half, 33)
    power = abs(np.fft.fft(split * np.hanning(half)[None, None, :, None], n=128, axis=2)) ** 2
    integrated = sum(np.roll(power, shift, axis=2) for shift in range(-2, 3))
    return np.asarray([np.minimum(held(a, b), held(b, a)) for a, b in integrated])


def main():
    ancestor = SimpleNamespace(**runpy.run_path(str(PARENT)))
    # The existing runner uses a higher score for deletion. This order puts
    # the physical branch first for the retrospective equal-count comparison.
    judge_order = (ARMS[1], ARMS[2], ARMS[0], ARMS[3])

    def rejection(wave, *args):
        return measure(wave)[..., (1, 2, 0, 3)]

    with patch.dict(ancestor.run.__globals__, dict(
        HERE=HERE, ARMS=judge_order, LIMITS=tuple(-k for k in LIMITS),
        MATCHED=tuple(-k for k in MATCHED), measure=rejection,
    )):
        ancestor.main()


if __name__ == "__main__":
    main()
