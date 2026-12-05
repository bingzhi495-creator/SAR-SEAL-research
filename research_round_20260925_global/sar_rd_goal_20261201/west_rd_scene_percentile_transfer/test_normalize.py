from unittest import TestCase

import numpy as np

from normalization import apply, reference


class PercentileTest(TestCase):
    def test_ranks_are_invariant_to_positive_scale_and_all_ties_are_identical(self):
        x = np.array([[1.], [1.], [4.], [9.]])
        g = np.zeros(len(x), dtype=int)
        a = apply(x, g, reference(x, g), kind="cdf")
        b = apply(x * 72. - 10., g, reference(x * 72. - 10., g), kind="cdf")
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a[0, 0], a[1, 0])
        self.assertLess(a[1, 0], a[2, 0])
        self.assertTrue(np.isfinite(a).all())

    def test_empty_support_keeps_missing_mask_and_uses_finite_fallback(self):
        x = np.array([[0., 2.], [2., 4.]])
        g = np.array([0, 0])
        probe = np.array([[4., np.nan], [np.nan, 2.]])
        out = apply(probe, np.array([2, 2]), reference(x, g), kind="cdf")
        self.assertEqual(out[0, 1], 0.)
        self.assertEqual(out[1, 0], 0.)
        np.testing.assert_array_equal(out[:, 2:], [[1., 0.], [0., 1.]])
