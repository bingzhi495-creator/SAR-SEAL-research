"""Hand-solvable budget checks and geometry-free shuffle checks."""
import unittest
import numpy as np

from fit_budget import optimize, permute


class CountModelTest(unittest.TestCase):
    def test_feasible_perfect_classification(self):
        z = np.zeros(8)
        positives = np.r_[np.ones(4, bool), np.zeros(4, bool)]
        x = np.column_stack((np.ones(8), np.where(positives, 1., -1.)))
        for goal in ("recall80", "known_budget3"):
            w, record = optimize(x, z, positives, goal, cutoff=0.)
            self.assertTrue(record["certified_optimal"])
            self.assertEqual(record["incumbent"]["cutoff_ship"], 4)
            self.assertEqual(record["incumbent"]["cutoff_nonship"], 0)
            self.assertTrue(np.all((x @ w >= 0.) == positives))

    def test_four_unavoidable_negatives_violate_three_budget(self):
        y = np.array([True, False, False, False, False])
        w, receipt = optimize(np.ones((5, 1)), np.array([1., 3., 3., 3., 3.]), y,
                             "known_budget3", cutoff=0., cap=.5)
        self.assertIsNone(w)
        self.assertEqual(receipt["status"], 2)
        self.assertEqual(receipt["unavoidable_negative"], 4)

    def test_shuffled_features_stay_in_same_logit_bin(self):
        z = np.r_[np.arange(12) / 100, 2 + np.arange(12) / 100]
        known = np.ones(24, bool)
        known[-1] = False
        x = np.arange(48).reshape(24, 2)
        p = permute(x, known, z, "20200724")
        np.testing.assert_array_equal(np.sort(p[:12], axis=0), np.sort(x[:12], axis=0))
        np.testing.assert_array_equal(np.sort(p[12:23], axis=0), np.sort(x[12:23], axis=0))
        np.testing.assert_array_equal(p[-1], x[-1])
        self.assertFalse(np.array_equal(p[:12], x[:12]))


if __name__ == "__main__":
    unittest.main()
