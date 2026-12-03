"""Regression checks for equal-role teacher controls."""
import unittest

import numpy as np

from distill import donors


class TeacherControl(unittest.TestCase):
    def test_distinct_same_label_donors_within_each_nonempty_rank_group(self):
        y = np.repeat([0, 1], 8)
        scores = np.tile(np.arange(8), 2)
        ix = donors(y, scores)
        np.testing.assert_array_equal(y[ix], y)
        np.testing.assert_array_equal(scores[ix] // 2, scores // 2)
        self.assertTrue(np.all(ix != np.arange(len(y))))

    def test_singleton_is_unchanged(self):
        got = donors(np.array([0, 1]), np.array([0.0, 0.0]))
        np.testing.assert_array_equal(got, [0, 1])


if __name__ == "__main__":
    unittest.main()
