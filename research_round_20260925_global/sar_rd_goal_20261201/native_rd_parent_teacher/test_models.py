"""Small controls for the public paired-view training experiment."""

import unittest

import numpy as np

from models import guard_scores, shuffled_indices


class MatchedControls(unittest.TestCase):
    def test_centered_signal_beats_a_guard_outlier(self):
        maps = np.zeros((3, 128, 33), dtype=np.float32)
        maps[1, 70:73, 15:18] = 0.75
        maps[2, 70:73, 4:7] = 0.75
        scores = guard_scores(maps)
        self.assertEqual(scores.shape, (2, 3))
        np.testing.assert_array_equal(scores[:, 0], scores[:, 2])
        self.assertTrue(np.all(scores[:, 1] > scores[:, 0]))

    def test_shuffle_preserves_groups_and_roles_and_moves_viable_rows(self):
        groups = np.array(["aa", "aa", "aa", "bb", "bb", "bb", "bb"])
        labels = np.array([1, 0, 0, 0, 1, 1, 0])
        shuffled = shuffled_indices(groups, labels, seed=11)
        np.testing.assert_array_equal(groups, groups[shuffled])
        np.testing.assert_array_equal(labels, labels[shuffled])
        np.testing.assert_array_equal(np.sort(shuffled), np.arange(len(shuffled)))
        self.assertEqual(np.sum(shuffled == np.arange(len(shuffled))), 1)


if __name__ == "__main__":
    unittest.main()
