"""Verify tapered distance, exact no-change outside support, and matched placebo."""
import unittest

import numpy as np

from model import apply, distance_weight, position_controls
from relative import features


class FacilityAdjustment(unittest.TestCase):
    def test_weight_and_score_adjustment_never_promote(self):
        original = np.array([[.8, 1, 4], [.2, 3, 4], [-1.2, 3, 9], [-2., 8, 9]])
        dist = np.array([0., 60., 120., np.inf])
        penalty = distance_weight(dist)
        np.testing.assert_array_equal(penalty, [1., .5, 0., 0.])
        new = apply(original, penalty, 2.)
        np.testing.assert_allclose(new[:, 0], [-1.2, -.8, -1.2, -2.])
        np.testing.assert_array_equal(new[:, 1:], original[:, 1:])

    def test_placebo_absence_uses_no_signal_in_either_arm(self):
        d = np.array([0., 30.])
        shifted = np.array([[0., 0.], [0., 60.]])
        support = np.array([[False, False], [True, True]])
        real, comparator = position_controls(d, shifted, support)
        np.testing.assert_array_equal(real, [0., .75])
        np.testing.assert_array_equal(comparator, [0., .75])


    def test_direction_uses_both_polarizations_and_rotates_on_same_support(self):
        east_gradient = np.broadcast_to(np.arange(5, dtype=float), (1, 2, 5, 5)).copy()
        mask = np.ones((1, 5, 5), dtype=bool)
        result = features(east_gradient, mask, np.array([[40., 0.]]))
        self.assertTrue(result["supported"][0])
        self.assertTrue(np.all(result["toward"] > 0))
        np.testing.assert_allclose(result["orthogonal"], 0., atol=1e-12)
        east_gradient[:, 1] *= -1
        opposed = features(east_gradient, mask, np.array([[40., 0.]]))
        self.assertEqual(opposed["toward"][0, 2], 0.)

if __name__ == "__main__":
    unittest.main()
