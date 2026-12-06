import unittest

import numpy as np

from study import measure


class DualLaneChecks(unittest.TestCase):
    def test_stationary_tone_has_zero_lane_protection(self):
        raw = np.ones((1, 64, 17), complex)
        raw[..., 7:10] = 4
        y = measure(raw)[0]
        self.assertGreater(y[4], 11.)
        np.testing.assert_allclose(y[:3], y[4], atol=1e-10)

    def test_coherent_moving_target_has_offstationary_protection(self):
        rng = np.random.default_rng(61)
        raw = rng.normal(size=(2, 64, 17)) + 1j * rng.normal(size=(2, 64, 17))
        t = np.arange(64)
        raw[:, :, 7:10] += 9 * np.exp(2j * np.pi * t[None, :, None] / 5)
        both = measure(raw)
        self.assertTrue(np.all(both[:, 5] > 10.))
        self.assertTrue(np.all(both[:, 0] > both[:, 4]))
        np.testing.assert_allclose(measure(raw * (2 + 1j)), both, atol=1e-9)


if __name__ == '__main__':
    unittest.main()
