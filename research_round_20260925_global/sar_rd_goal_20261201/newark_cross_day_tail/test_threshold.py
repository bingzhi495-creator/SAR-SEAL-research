"""Thresholds include equal scores together and test the numeric value as locked."""

import unittest

import numpy as np

from experiment import counts, prefix_scan, choose_lock


class ThresholdTest(unittest.TestCase):
    def test_tie_group_cannot_be_split_to_admit_only_true_score(self):
        x = np.array([.8, .9, .9])
        allowed = np.array([[False, True, False], [True, False, False]])
        points = prefix_scan(x, allowed)
        np.testing.assert_array_equal([v["alarms"] for v in points], [0, 2, 3])
        frozen = choose_lock(points, 0)
        self.assertEqual(frozen["matched"], 0)
        self.assertGreater(frozen["threshold"], .9)
        other = counts(np.array([.9, .91]), np.zeros((1, 2), bool), frozen["threshold"])
        self.assertEqual((other["matched"], other["extra"]), (0, 1))


if __name__ == "__main__":
    unittest.main()

