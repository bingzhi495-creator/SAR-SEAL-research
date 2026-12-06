import unittest

import numpy as np

from study import measure


class RangeCurvatureCheck(unittest.TestCase):
    def test_affine_background_cancels_and_compact_echo_survives(self):
        time = np.arange(64)
        waveform = np.exp(2j * np.pi * 15 * time / 128)
        affine = 1. + .04 * np.arange(17) + .1j
        windows = np.broadcast_to(waveform[None, :, None] * affine, (2, 64, 17)).copy()
        windows[1, :, 8] += 3 * waveform
        y = measure(windows)
        self.assertAlmostEqual(y[0, 0], 0.)
        self.assertAlmostEqual(y[0, 2], 0.)
        self.assertLess(y[1, 0], -100.)
        self.assertLess(y[1, 2], -100.)
        self.assertGreater(y[1, 1], -15.)
        np.testing.assert_allclose(measure(windows * (1.3 + 2j)), y, atol=1e-10)

    def test_missing_center_falls_back(self):
        windows = np.ones((1, 64, 17), complex)
        windows[..., 8] = 0
        self.assertTrue(np.isnan(measure(windows)).all())


if __name__ == "__main__":
    unittest.main()
