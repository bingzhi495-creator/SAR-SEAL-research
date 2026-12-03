import unittest

import numpy as np

from recovery import window_valid, threshold_floor


class WindowAdmissionTest(unittest.TestCase):
    def test_requires_observed_target_both_halves_and_nonzero_guard(self):
        waves = np.ones((4, 32, 9), dtype=complex)
        waves[1, :16, 3:6] = 0.
        waves[2, :, [0, 1, 7, 8]] = 0.
        waves[3, 18, 4] = np.nan
        np.testing.assert_array_equal(window_valid(waves), [True, False, False, False])

    def test_center64_guard_excludes_the_four_transition_columns(self):
        waves = np.zeros((1, 64, 17), dtype=complex)
        waves[..., 5:12] = 1.
        np.testing.assert_array_equal(window_valid(waves), [False])
        waves[..., 12] = 1.
        np.testing.assert_array_equal(window_valid(waves), [True])

    def test_optimistic_threshold_must_exclude_all_ties_at_boundary(self):
        self.assertEqual(threshold_floor(np.array([9., 8., 8., 8., 7.]), 3), 8.)
        self.assertIsNone(threshold_floor(np.array([9., 8.]), 3))
