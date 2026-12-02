import unittest
import numpy as np
from route import Footprint, group_ends, area_prefix, covered_targets


class FootprintTests(unittest.TestCase):
    def test_incremental_union_nominal_extent_and_mask(self):
        valid = np.ones((7, 8), bool)
        valid[3, 4] = valid[3, 5] = False
        footprint = Footprint(np.pad(valid, 2), (8, 18), [[9, 13, 19, 23], [11, 15, 22, 26]])
        self.assertEqual(footprint.workload(1), (9, 16))
        self.assertEqual(footprint.workload(2), (21, 30))
        self.assertTrue(footprint.inside([[11, 22]], 1).item())
        self.assertFalse(footprint.inside([[13, 24]], 2).item())

    def test_whole_tie_groups_and_uncovered_reference(self):
        ends = group_ends([3., 2., 2., 1.])
        self.assertEqual(area_prefix([0, 4, 6, 8, 9], ends, 7), 1)
        self.assertEqual(area_prefix([0, 4, 6, 8, 9], ends, 8), 3)
        self.assertEqual(covered_targets(np.array([2, 0, 3, 1]), 2), 2)


if __name__ == "__main__":
    unittest.main()
