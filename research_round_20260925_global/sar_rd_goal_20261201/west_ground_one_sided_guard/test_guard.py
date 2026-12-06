import unittest

import numpy as np
import torch

from study import draw, penalty


class GuardTest(unittest.TestCase):
    def test_penalty_checks_upward_crossing_of_predeclared_boundary(self):
        score = torch.tensor([-0.1, 0.1])
        delta = torch.tensor([0.2, -0.1])
        self.assertAlmostEqual(float(penalty("bce", score, delta)), 0)
        self.assertAlmostEqual(float(penalty("positive_anchor", score, delta)), 0.02)
        self.assertAlmostEqual(float(penalty("crossing_anchor", score, delta)), 0.00125)

    def test_subthreshold_increase_is_penalized_only_by_unconditional_guard(self):
        score = torch.tensor([-0.1, 0.1])
        delta = torch.tensor([0.05, 0.05])
        self.assertAlmostEqual(float(penalty("positive_anchor", score, delta)), 0.0025)
        self.assertEqual(float(penalty("crossing_anchor", score, delta)), 0)

    def test_anchor_sampling_is_deterministic_and_balances_present_strata(self):
        strata = np.array([2, 2, 8, 12, 12, 12])
        first = draw(strata, steps=7, seed=29, batch=4)
        self.assertEqual(first.shape, (7, 4))
        np.testing.assert_array_equal(first, draw(strata, steps=7, seed=29, batch=4))
        keys, counts = np.unique(strata[first], return_counts=True)
        np.testing.assert_array_equal(keys, [2, 8, 12])
        self.assertEqual(sorted(counts.tolist()), [9, 9, 10])


if __name__ == "__main__":
    unittest.main()
