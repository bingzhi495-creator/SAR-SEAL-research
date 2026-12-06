import unittest

import numpy as np

from study import ARMS, measure


class FlankPrediction(unittest.TestCase):
    def test_center_blind_slope_and_sign_control(self):
        columns = np.arange(-16, 17)
        frequencies = 20 + .5 * columns
        wave = np.exp(2j * np.pi * np.arange(128)[:, None] * frequencies / 128)
        ridge, flat, reflected, offset = measure(wave[None])[0]
        self.assertGreater(ridge, .95)
        self.assertGreater(ridge, flat)
        self.assertGreater(ridge, reflected + .15)
        self.assertGreater(ridge, offset + .7)

    def test_flanks_reject_an_unpredicted_center(self):
        same = np.exp(2j * np.pi * np.arange(64)[:, None] * np.full(33, 20) / 128)
        shifted = same.copy()
        shifted[:, 15:18] *= np.exp(2j * np.pi * 32 * np.arange(64)[:, None] / 128)
        self.assertGreater(measure(same[None])[0, 0], .99)
        self.assertLess(measure(shifted[None])[0, 0], .01)
        np.testing.assert_allclose(measure(same[None] * (1.2 - 0.4j)), measure(same[None]), atol=1e-12)
        self.assertEqual(measure(np.empty((0, 8, 33))).shape, (0, len(ARMS)))


if __name__ == "__main__":
    unittest.main()
