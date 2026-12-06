import unittest

import numpy as np

from study import add_angle_control, matched_cut


class ControlCheck(unittest.TestCase):
    def test_angle_control_uses_same_candidates_and_multiset(self):
        angle = np.array([31., 32., 33., 35., 36., 38., 40., 42., 43., 44., np.nan, 39.])
        k = np.arange(len(angle), dtype=float)
        region = np.array([0] * 11 + [1])
        swapped, common = add_angle_control(angle, k, region)
        np.testing.assert_array_equal(np.flatnonzero(common), np.arange(10))
        np.testing.assert_array_equal(np.sort(swapped[common]), angle[:10])
        np.testing.assert_array_equal(swapped[:4], [32., 31., 35., 33.])

    def test_equal_count_at_ties_and_missing(self):
        current = np.array([1., 1., np.nan, 0., 2.])
        np.testing.assert_array_equal(matched_cut(current, 2), [True, False, False, True, False])
        np.testing.assert_array_equal(matched_cut(current, 0), np.zeros(5, dtype=bool))


if __name__ == '__main__':
    unittest.main()
