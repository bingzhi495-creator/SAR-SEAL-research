import unittest

import numpy as np

from study import measure


class ApertureCheck(unittest.TestCase):
    def test_continuous_carrier_and_first_half_transient(self):
        time = np.arange(64)
        carrier = np.exp(2j * np.pi * 11 * time / 128)
        wave = np.broadcast_to(carrier[None, :, None], (2, 64, 17)).copy()
        wave[0, :, 8] *= 2
        wave[1, :32, 8] *= 3
        wave[1, 32:, 8] *= .25
        features = measure(wave)
        np.testing.assert_allclose(features[0], -20 * np.log10(2), atol=1e-11)
        np.testing.assert_allclose(features[1, [0, 1, 3]], -20 * np.log10(1.625), atol=1e-11)
        self.assertAlmostEqual(features[1, 2], -20 * np.log10(.25))
        np.testing.assert_allclose(measure((1.2-1j) * wave), features, atol=1e-11)

    def test_missing_half_falls_back(self):
        wave = np.ones((1, 64, 17), complex)
        wave[0, 32:, 8] = 0.
        self.assertTrue(np.isnan(measure(wave)).all())


if __name__ == "__main__":
    unittest.main()
