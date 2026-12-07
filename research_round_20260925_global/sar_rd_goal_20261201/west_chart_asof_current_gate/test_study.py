import unittest

import numpy as np

from study import attach


class SiteSupportTest(unittest.TestCase):
    def test_no_site_can_remove_a_candidate_without_independent_disk_support(self):
        positions = np.array([[0., 0.], [20., 0.], [300., 0.]])
        sites = np.array([[1., 0.], [22., 0.], [301., 0.]])
        indexes, pairs = attach(positions, sites, [False, True, False], radius=5)
        np.testing.assert_array_equal(indexes, [1])
        np.testing.assert_array_equal(pairs, [[[20., 0.], [22., 0.]]])
        self.assertEqual(len(attach(positions, sites, [False] * 3, radius=5)[0]), 0)


if __name__ == "__main__":
    unittest.main()
