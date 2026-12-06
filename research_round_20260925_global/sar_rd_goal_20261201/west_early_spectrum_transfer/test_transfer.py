import unittest

import numpy as np

from study import measured_features


class MatchedFeaturesTest(unittest.TestCase):
    def test_common_power_and_spectrum_use_same_samples(self):
        t = np.arange(64)
        z = np.tile(np.exp(-2j * np.pi * .25 * t), (17, 1)).T
        z[:, 8] = 4 * np.exp(2j * np.pi * .125 * t)
        power, aligned, shifted = measured_features(z[None])[0]
        self.assertGreater(power, 0)
        self.assertGreater(aligned, shifted + .40)
        np.testing.assert_allclose(measured_features(z[None] * (3+2j))[0],
                                   [power, aligned, shifted], atol=1e-12)
