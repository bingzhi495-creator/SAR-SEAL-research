"""Tests for comparing coast-specific and globally available negative anchors."""
import unittest

import numpy as np

from study import branch_score, fit_branch


class ShoreTest(unittest.TestCase):
    def test_absent_coast_falls_back_in_same_signal_regime(self):
        x = np.array([[0., 1.], [1., 0.], [2., 2.]])
        group = np.array([0, 0, 1])
        coast = np.array([0, 2, 0])
        charge = np.array([True, True, False])
        bank = fit_branch(x, group, coast, charge, 3)
        query = np.array([[.5, .5], [.5, .5], [.5, .5]])
        scores = branch_score(query, [0, 0, 1], [0, 1, 1], bank)
        self.assertGreater(scores[0], scores[1])
        self.assertTrue(np.isfinite(scores[1]))
        self.assertEqual(scores[2], -np.inf)


if __name__ == "__main__":
    unittest.main()
