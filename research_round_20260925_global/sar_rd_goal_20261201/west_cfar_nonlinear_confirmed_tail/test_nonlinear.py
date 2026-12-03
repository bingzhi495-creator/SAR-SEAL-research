"""Numerical and support controls for the earlier-only nonlinear ranking."""

import unittest
import numpy as np
import torch

from nonlinear import design, empirical_map, fit_scale, mismatch, pair_risk, remap


class ScoreTests(unittest.TestCase):
    def test_shuffled_controls_preserve_all_raw_and_bin_marginals(self):
        score = np.zeros((12, 6), dtype=float)
        score[:, 0] = np.repeat([.1, .6, 1.1], 4)
        score[:, 1:] = np.arange(60).reshape(12, 5)
        wrong, count = mismatch("20200724", score)
        np.testing.assert_array_equal(wrong[:, 0], score[:, 0])
        for value in np.unique(score[:, 0]):
            use = score[:, 0] == value
            np.testing.assert_array_equal(np.sort(wrong[use, 1:], axis=0), np.sort(score[use, 1:], axis=0))
        self.assertEqual(count, len(score))
        self.assertEqual(design(score, fit_scale(score), linear=False).shape, (12, 27))

    def test_entropic_tail_has_larger_gradient_on_worst_known_negative(self):
        values = torch.tensor([.05, .5, 2.0], dtype=torch.float64, requires_grad=True)
        pair_risk(values, tail=True).backward()
        self.assertGreater(float(values.grad[-1]), float(values.grad[0]))
        self.assertAlmostEqual(float(values.grad.sum()), 1.)

    def test_quantile_remapping_remains_monotone_past_observed_bounds(self):
        x = np.array([-2, -1, 0, 8])
        y = np.array([-1, 0, 1, 3])
        query = np.linspace(-4, 11, 100)
        rank = remap(query, empirical_map(x, y))
        self.assertTrue(np.all(np.diff(rank) > 0))
        self.assertLess(rank[0], y[0])
        self.assertGreater(rank[-1], y[-1])


if __name__ == "__main__":
    unittest.main()
