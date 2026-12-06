import unittest

import numpy as np

from study import power_readout, score_order


class NarrowGuardTest(unittest.TestCase):
    def test_central_signal_scores_above_displaced_noise_and_gain_is_irrelevant(self):
        rng = np.random.default_rng(115)
        wave = rng.standard_normal((64, 33)) + 1j * rng.standard_normal((64, 33))
        wave[:, 15:18] += 60 * np.exp(2j * np.pi * np.arange(64)[:, None] / 16)
        score = power_readout(wave)
        self.assertGreater(score, 10)
        self.assertAlmostEqual(score, power_readout(wave * (3 + 2j)), places=12)
        wave[23] = 0
        self.assertTrue(np.isnan(power_readout(wave)))

    def test_matched_count_control_uses_original_score_and_stable_grid(self):
        calls = np.array([[.8, 1, 2], [1., 3, 4], [1., 1, 9], [.9, 0, 0]])
        self.assertEqual(score_order(calls, np.array([0, 1, 2]), 2).tolist(), [2, 1])
