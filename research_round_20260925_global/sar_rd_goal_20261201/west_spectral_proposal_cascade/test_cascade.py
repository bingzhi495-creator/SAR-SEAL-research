import unittest

import numpy as np

from cascade import fused_rank, preferred_trial


class CascadeTest(unittest.TestCase):
    def test_fused_rank_preserves_ties_in_component(self):
        p = np.array([2., 3., 3.])
        q = np.array([5., 4., 6.])
        np.testing.assert_allclose(fused_rank(p, q), [.375, .4375, .6875])

    def test_less_expensive_among_equal_ship_gains(self):
        cases = [{"matches": 0, "extra": 0, "total": 0},
                 {"matches": 3, "extra": 0, "total": 3},
                 {"matches": 3, "extra": 0, "total": 4},
                 {"matches": 14, "extra": 2, "total": 16}]
        self.assertEqual(preferred_trial(cases, 2, 0, 1), cases[1])

    def test_no_admission_at_failing_early_precision(self):
        cases = [{"matches": 0, "extra": 0, "total": 0}, {"matches": 2, "extra": 1, "total": 3}]
        self.assertEqual(preferred_trial(cases, 2, 0, 1), cases[0])


if __name__ == "__main__":
    unittest.main()
