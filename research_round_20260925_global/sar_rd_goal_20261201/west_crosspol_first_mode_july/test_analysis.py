import unittest

import numpy as np

from analysis_july import cv_report, pair_up


class PilotControls(unittest.TestCase):
    def test_matching_preserves_swath_power_caliper_and_maximizes_pairs(self):
        role = np.array([2, 2, 1, 1, 1, 1])
        swath = np.array(["1", "1", "1", "1", "2", "1"])
        covariates = np.array([[.12, 0, 0], [.35, 0, 0], [.20, 0, 0], [0, 0, 0],
                               [.12, 0, 0], [.35, 0, 30]])
        observed = pair_up(role, swath, covariates, np.array([.25, 6, 6]))
        self.assertEqual(set(map(tuple, observed)), {(0, 3), (1, 2)})

    def test_fold_components_have_identical_out_of_fold_rows(self):
        role = np.tile([1, 2], 8)
        swath = np.repeat(["1", "2"], 8)
        group = np.repeat(np.arange(8), 2)
        base = np.zeros((16, 3))
        shape = np.column_stack((role, -role, np.ones(len(role))))
        answer = cv_report(role, swath, base, shape, group)
        self.assertEqual(answer["geographic_blocks"], 8)
        self.assertTrue(all(a == b for a, b in answer["fold_ship_nonship_counts"]))
        values = answer["pooled_out_of_fold"]
        self.assertAlmostEqual(values["score_and_powers"]["auc"], .5)
        self.assertAlmostEqual(values["actual"]["auc"], 1)
        self.assertAlmostEqual(values["shift_vh"]["auc"], 1)
        self.assertAlmostEqual(values["scramble_vh"]["logloss"], values["score_and_powers"]["logloss"])


if __name__ == "__main__":
    unittest.main()
