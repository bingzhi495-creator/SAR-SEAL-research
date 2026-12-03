import unittest

import numpy as np

from capacity import permute_triplets, score_strata


class CapacityPlaceboTest(unittest.TestCase):
    def test_joint_triplets_move_only_within_equal_opportunity_groups(self):
        original = np.repeat(np.arange(4, dtype=float), 5)
        triple = np.c_[np.arange(20), 10 + np.arange(20), 100 - np.arange(20)].astype(float)
        triple[4] = np.nan
        joined = np.column_stack((original, triple))
        dates = np.array(["a"] * 15 + ["b"] * 5)
        groups = score_strata(joined, dates, 2.0)
        moved, receipt = permute_triplets(joined, groups, seed=11)

        np.testing.assert_array_equal(moved[:, 0], original)
        np.testing.assert_array_equal(np.isfinite(moved), np.isfinite(joined))
        for group in groups:
            if np.isfinite(joined[group, -3:]).any() and len(group) > 1:
                self.assertTrue(np.all(moved[group, 1] != joined[group, 1]))
                self.assertEqual(sorted(map(tuple, moved[group, 1:])), sorted(map(tuple, joined[group, 1:])))
        self.assertEqual(receipt["moved_sites"], 19)
        self.assertTrue(all(len(set(dates[group])) == 1 for group in groups))
        self.assertTrue(all(len(set(original[group] >= 2)) == 1 for group in groups))


if __name__ == "__main__":
    unittest.main()
