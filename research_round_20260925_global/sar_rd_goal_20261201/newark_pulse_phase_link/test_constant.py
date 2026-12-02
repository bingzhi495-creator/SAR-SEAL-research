"""Exact checks of the interwindow phase controls."""

import numpy as np

from experiment import measures


def synthetic_check():
    span = np.arange(256)
    short = np.ones(64, dtype=complex)
    values = np.stack((np.tile(short, 4), np.repeat([1, 1j, -1, -1j], 64)))
    versions = measures(values, span)
    assert versions["phase_link"][0] > .65
    assert versions["phase_link"][1] < 1e-25
    np.testing.assert_allclose(versions["window_energy"], .65625, atol=1e-12)
    np.testing.assert_allclose(versions["repeat64"], [.65625, .328125], atol=1e-12)
    assert versions["shift_frequency"][0] < 1e-7


if __name__ == "__main__":
    synthetic_check()


