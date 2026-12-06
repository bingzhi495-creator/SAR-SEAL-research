import unittest

import numpy as np

from study import join_keys


class CoordinateJoinTest(unittest.TestCase):
    def test_reordered_old_keys_match_and_missing_stays_missing(self):
        old = np.array([[4, 9], [8, 1], [2, 3]])
        new = np.array([[2, 3], [4, 9], [6, 2]])
        np.testing.assert_array_equal(join_keys(old, new), [2, 0, -1])
        with self.assertRaises(ValueError):
            join_keys(np.r_[old, [[4, 9]]], new)
