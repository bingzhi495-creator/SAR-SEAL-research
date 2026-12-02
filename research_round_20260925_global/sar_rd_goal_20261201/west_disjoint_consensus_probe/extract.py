"""Read normalized narrowband persistence from four measured nonoverlapping RD windows."""

from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "west_nested_rd_observability"))
from measure import phase_coordinates

FREQUENCY = ("true", "offset")
VIEWS = ("center64", "whole256", "second_highest", "lowest", "median", "occurrence")
METRICS = ("inner3", "center")
FLAT = np.array([1. / 3., 1. / 9.])


def stationary_trace(raw, prm, center, row, col):
    """Extract all real range-compressed samples on the preselected static path."""
    times = np.arange(center - 128, center + 128)
    bins, _, _ = phase_coordinates(prm, times, row, col)
    if times[0] < 0 or times[-1] >= len(raw) or np.any((bins < 0) | (bins >= 511)):
        raise ValueError("The original two-point range and 256-pulse support must be complete")
    left = np.floor(bins).astype(int)
    offset = bins - left
    value = (1. - offset) * raw[times, left] + offset * raw[times, left + 1]
    mid = center - .5
    _, frequency, slope = phase_coordinates(prm, mid, row, col)
    t = times - mid
    return value * np.exp(-2j * np.pi * (t * frequency + .5 * slope * t**2))


def readout(samples):
    """Return the same nine-frequency-normalized readout for true and offset bands."""
    n = len(samples)
    taper = np.hanning(n)
    time = samples * taper / np.linalg.norm(taper)
    spec = np.fft.fft(time)
    indices = ((np.arange(-4, 5)[None, :] + np.array([0, 16])[:, None]) * (n // 64)) % n
    power = np.abs(spec[indices]) ** 2
    scale = power.sum(axis=1)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("The two sampled nine-frequency power totals must be positive")
    fractions = power / scale[:, None]
    return np.column_stack((fractions[:, 3:6].sum(axis=1), fractions[:, 4]))


def from_trace(trace):
    if len(trace) != 256:
        raise ValueError("Exactly 256 measured pulse samples are required")
    middle = trace[96:160]
    windows = np.stack([readout(window) for window in trace.reshape(4, 64)], axis=1)
    ordered = np.sort(windows, axis=1)
    values = np.stack((readout(middle), readout(trace), ordered[:, -2],
                       ordered[:, 0], (ordered[:, 1] + ordered[:, 2]) / 2,
                       (windows > FLAT).mean(axis=1)), axis=1)
    assert values.shape == (len(FREQUENCY), len(VIEWS), len(METRICS))
    assert np.isfinite(values).all() and np.all((0 <= values) & (values <= 1))
    return values, 10. * np.log10(np.mean(np.abs(middle) ** 2))


def extract(raw, prm, center, row, col):
    return from_trace(stationary_trace(raw, prm, center, row, col))
