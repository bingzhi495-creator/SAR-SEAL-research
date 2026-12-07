"""Check the short-first execution policy with fixed synthetic score tables."""
import unittest

import numpy as np

from branch_windows import plans, quota


class PolicyTest(unittest.TestCase):
    def test_only_longest_peak_is_used_in_64_pool_first(self):
        pooled = np.array([[.91, .95, .96], [.96, .89, .96], [.90,.91,.90], [np.nan]*3])
        ridge = np.array([[.69,.68,.70], [.68,.72,.75], [.72,.67,.80], [np.nan]*3])
        p = plans(pooled, ridge)
        np.testing.assert_equal(p["pooled64_ridge_longest"], [True,False,True,False])
        np.testing.assert_equal(p["all_longest"], [False,True,True,False])

    def test_budget_skips_invalid_and_already_explained_rows(self):
        outputs = quota(np.array([128,64,16,0]), np.array([True,False,False,False]))
        self.assertEqual(outputs["baseline_pool_pulse_inputs"], 208)
        self.assertEqual(outputs["limited_pool_pulse_inputs"], 144)
        self.assertEqual(outputs["cascaded_long_ridge_pulse_inputs"], 80)
        self.assertEqual(outputs["long_peak_evaluations_skipped"], 1)


if __name__ == "__main__":
    unittest.main()
