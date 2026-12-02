"""Deterministic geometry and spectral checks for the local native RD sampling."""

import numpy as np

from axis_features import summarize


def check_synthetic():
    times = np.arange(64)
    signals = (1 + .8*np.exp(2j*np.pi*times[:, None]*21/64)) * np.ones((1, 9))
    signals[:, 3:6] *= 2
    taper = np.hanning(64)
    light, low, shifted = summarize(signals[None], taper)[0]
    np.testing.assert_allclose(light, np.log10(4), atol=1e-13)
    assert low > .99 and shifted < 1e-5
    light2, low2, shifted2 = summarize(signals[None] * (3+4j), taper)[0]
    np.testing.assert_allclose([light, low, shifted], [light2, low2, shifted2], atol=1e-12)


if __name__ == "__main__":
    check_synthetic()


