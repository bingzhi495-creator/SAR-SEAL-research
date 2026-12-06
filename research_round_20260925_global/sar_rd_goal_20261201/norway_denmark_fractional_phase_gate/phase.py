"""Fixed full-Hann, split-phase scores with a matched fractional-bin sign control."""

import numpy as np


N = 64
HALF = N // 2
T = np.arange(N)
WINDOW = np.hanning(N)
FREQUENCY = np.exp(-2j * np.pi * (T[:, None] - HALF) * T[None, :] / N)
HALF_CENTRE_GAP = (
    np.average(T[HALF:], weights=WINDOW[HALF:]) -
    np.average(T[:HALF], weights=WINDOW[:HALF])
)
CUTOFF = np.sqrt(.5)
PHASE_BRANCHES = ("integer_bin", "physical_sign", "opposite_sign")


def fractional_phase(trace, bin_, *, window=WINDOW):
    """Return phase-only comparisons from the same measured candidate and taper."""
    tapered = np.asarray(trace) * window
    neighbours = (bin_ + np.array([-1, 0, 1])) % N
    spectrum = FREQUENCY[neighbours] @ tapered
    power = np.abs(spectrum) ** 2
    offset = 0.
    if np.isfinite(power).all() and (power > 0.).all() and power[1] >= max(power[0], power[2]):
        left, centre, right = np.log(power)
        curvature = left - 2. * centre + right
        if curvature < 0.:
            offset = float(np.clip(.5 * (left - right) / curvature, -.5, .5))
    demodulated = FREQUENCY[bin_] * tapered
    a = demodulated[:HALF].sum()
    b = demodulated[HALF:].sum()
    den = abs(a) ** 2 + abs(b) ** 2
    cross = 2. * a * b.conjugate() / den if den else 0j
    angle = 2. * np.pi * offset * HALF_CENTRE_GAP / N
    correction = np.exp(1j * angle)
    return dict(offset_bins=offset, integer_bin=float(cross.real),
                physical_sign=float((cross * correction).real),
                opposite_sign=float((cross * correction.conjugate()).real))
