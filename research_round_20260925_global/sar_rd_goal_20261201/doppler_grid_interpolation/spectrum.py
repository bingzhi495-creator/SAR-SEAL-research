"""Evaluate the same measured slow-time data on coarser and denser frequency grids."""

import numpy as np


def power_grid(compressed, times, points, nominal_pri):
    times = np.asarray(times, dtype=np.float64)
    n = len(times)
    assert n == len(compressed) and points >= n and nominal_pri > 0
    assert np.all(np.diff(times) > 0) and np.isfinite(compressed).all()
    clock = times - times[0]
    hz = np.fft.fftshift(np.fft.fftfreq(points, nominal_pri))
    tapered = compressed * np.hanning(n)[:, None]
    error_phase = np.pi * np.max(np.abs(clock - nominal_pri * np.arange(n))) / nominal_pri
    if error_phase < 1e-6:
        spectrum = np.fft.fftshift(np.fft.fft(tapered, n=points, axis=0), axes=0)
    else:
        phase = np.exp(-2j * np.pi * hz[:, None] * clock)
        spectrum = phase @ tapered
    return np.abs(spectrum) ** 2 / n, hz
