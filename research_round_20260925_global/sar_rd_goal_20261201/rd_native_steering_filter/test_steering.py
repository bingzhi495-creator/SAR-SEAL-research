"""Numeric controls for signed steering and center amplitude invariance."""
import numpy as np
from steering import APERTURE, CLOSE, FAR, phase_charges, spectral_contrast, broadband_contrast


def test_signed_correction():
    time = np.arange(APERTURE) - (APERTURE - 1)/2.
    linear = np.full((1,9), .07)
    charge = phase_charges(time[None], linear, np.full((1,9), -.0002), .0025)
    actual = np.exp(2j*np.pi*charge[2])
    received = actual.copy()
    received[...,CLOSE] *= 2.0
    spectra = [spectral_contrast(received*np.exp(-2j*np.pi*v)) for v in charge]
    assert abs(spectra[2][1][0]) < 1e-10
    assert abs(spectra[0][1][0]) > .1
    assert abs(spectra[1][1][0]) > .1
    assert abs(spectra[3][1][0]) > .1
    for phase in charge:
        demodulated = received*np.exp(-2j*np.pi*phase)
        np.testing.assert_allclose(broadband_contrast(demodulated), np.log10(4.))
    np.testing.assert_allclose(spectra[2][0], np.log10(4.))
    restored = received*np.exp(-2j*np.pi*charge[2])
    np.testing.assert_allclose(spectral_contrast(2j*restored)[0], spectra[2][0])


if __name__ == "__main__":
    test_signed_correction()
