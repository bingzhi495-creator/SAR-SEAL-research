"""Synthetic ground checks for the reciprocal frequency reader."""
import unittest

import numpy as np

from drift import scores


class DriftTest(unittest.TestCase):
    def test_true_half_frequency_drift_crosses_circular_grid(self):
        pulses = np.arange(32)
        tones = np.array([126, 6])
        center_and_near = np.exp(2j * np.pi * tones[:, None] * pulses / 128)
        wave = np.exp(2j * np.pi * 35 * pulses[None, :, None] / 128)
        wave = np.broadcast_to(wave, (2, 32, 33)).copy()
        wave[:, :, [11, 13, 15, 16, 17, 19, 21]] = center_and_near[..., None]
        result = scores(wave.reshape(1, 64, 33))[0]
        self.assertGreater(result[0], .99999)
        self.assertLess(result[1], .05)
        self.assertLess(result[2], .05)
        self.assertLess(result[3], .7)
        np.testing.assert_allclose(scores((-2+4j) * wave.reshape(1, 64, 33))[0], result, atol=1e-13)
        self.assertTrue(np.isnan(scores(wave[:, :16].reshape(1, 32, 33))).all())


if __name__ == "__main__":
    unittest.main()
