import unittest
import numpy as np
from scipy.spatial import cKDTree

from study import history_masks


class HistoryMasksTest(unittest.TestCase):
    def test_evidence_requires_distinct_dates_and_protects_unresolved(self):
        points = np.array([[0., 0, 0], [1., 0, 0], [1000., 0, 0], [1001., 0, 0],
                           [1002., 0, 0], [2000., 0, 0], [2001., 0, 0], [2002., 0, 0]])
        roles = np.array(["nonship", "nonship", "nonship", "nonship", "nonship",
                          "nonship", "nonship", "unknown"])
        days = np.array(["a", "a", "a", "b", "c", "a", "b", "c"])
        flags, covered = history_masks(cKDTree(points), days, {"real": roles},
                                       np.array([[0., 0, 0], [1000., 0, 0], [2000., 0, 0], [3000., 0, 0]]))
        self.assertEqual(flags["real"][1].tolist(), [True, True, False, False])
        self.assertEqual(flags["real"][2].tolist(), [False, True, False, False])
        self.assertEqual(flags["real"][3].tolist(), [False, True, False, False])
        self.assertEqual(covered.tolist(), [True, True, True, False])


if __name__ == "__main__":
    unittest.main()
