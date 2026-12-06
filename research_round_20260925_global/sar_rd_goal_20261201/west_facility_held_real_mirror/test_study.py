"""Synthetic checks of the physical held-out predictor and residual guard."""
import unittest

import numpy as np

from study import measures


class PredictionTest(unittest.TestCase):
    def test_true_reference_beats_mirror_with_weak_absolute_residual(self):
        t = np.arange(128)
        real = np.exp(.025j * t + .00029j * t**2)
        mirror = np.exp(.31j * t)
        guard = np.exp(.55j * t) * .02
        source = np.asarray([1.2j * real, real, mirror, *[guard] * 4])
        score, dominates, protect = measures(source)
        self.assertGreater(score[0].min(), .999)
        self.assertLess(score[1].max(), .25)
        self.assertEqual(dominates.tolist(), [True, False])
        self.assertFalse(protect[0])

    def test_candidate_residual_including_zero_frequency_is_protected(self):
        t = np.arange(128)
        real = np.exp(2j * np.pi * t * .08203125)
        mirror = np.exp(2j * np.pi * t * .19)
        guard = np.exp(.42j * t) * .02
        source = np.asarray([real + .3, real, mirror, *[guard] * 4])
        _, dominates, protect = measures(source)
        self.assertTrue(dominates[0])
        self.assertTrue(protect[0])

    def test_half_amplitude_reversal_invalidates_prediction(self):
        t = np.arange(128)
        real = np.exp(.025j * t + .00029j * t**2)
        mirror = np.exp(.31j * t)
        guard = np.full(len(t), .1)
        candidate = real * np.where(t >= len(t)//2, 1., -1.)
        _, dominates, _ = measures(np.asarray([candidate, real, mirror, *[guard] * 4]))
        self.assertFalse(dominates[0])


if __name__ == "__main__":
    unittest.main()
