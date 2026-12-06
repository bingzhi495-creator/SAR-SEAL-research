import unittest

import numpy as np

from study import locations, measure


class ComplexLocation(unittest.TestCase):
    def test_common_scaling_and_stable_tone(self):
        times = np.arange(32)
        tone = np.exp(2j * np.pi * 7 * times / 128)
        wave = tone[None, :, None] * np.ones((1, 1, 33))
        wave[..., 15:18] *= 4
        measured = measure(wave)
        self.assertTrue(np.all(np.abs(measured + 20 * np.log10(4)) < 0.02))
        np.testing.assert_allclose(measure(wave * (2.4 - 1.7j)), measured, atol=1e-9)

    def test_outlier_affects_mean_more(self):
        wave = np.ones((1, 32, 1), complex)
        wave[:, :3] *= 20 + 10j
        mean, clipped, huber = np.abs(locations(wave) - 1)[0, :, 0]
        self.assertLess(clipped, mean)
        self.assertLess(huber, mean)


if __name__ == "__main__":
    unittest.main()
