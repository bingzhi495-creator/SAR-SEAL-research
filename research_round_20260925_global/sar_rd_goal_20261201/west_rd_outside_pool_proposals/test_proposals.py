"""Synthetic constraints for sparse peak selection."""
import unittest

import numpy as np

from proposals import nms, joint_limit


class Selection(unittest.TestCase):
    def test_exact_same_position_or_close_neighbor_suppression(self):
        rows = np.array([[9, 0, 0], [8, 0, 12], [7, 0, 13], [6, 0, 25]])
        np.testing.assert_array_equal(nms(rows, 12)[:, 0], [9, 7])

    def test_last_equal_score_group_is_excluded(self):
        arr = np.array([[4,0,0],[3,0,0],[3,0,0],[2,0,0]])
        np.testing.assert_array_equal(joint_limit(arr,2)[:, 0],[4])

if __name__=="__main__":
    unittest.main()
