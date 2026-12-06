import unittest

import numpy as np

from study import contrasts


class EqualSupportTest(unittest.TestCase):
    def test_peak_must_share_pixel_and_have_three_arm_support(self):
        values = np.zeros((3, 8, 2), dtype=float)
        disk = np.arange(8) < 5
        ring = ~disk
        values[0, 0] = [15, 0]
        values[0, 1] = [0, 15]
        values[0, 2] = [14, 14]
        values[2, 2, 0] = np.nan
        values[0, 3] = [7, 6]
        values[1, 3] = [5, 5]
        reply = contrasts(values, disk, ring, min_ring=3)
        self.assertEqual(reply["n_disk"], 4)
        self.assertEqual(reply["n_ring"], 3)
        self.assertEqual(reply["joint"], [6., 5., 0.])
        self.assertEqual(reply["vv"], [15., 5., 0.])
        self.assertEqual(reply["vh"], [15., 5., 0.])

    def test_missing_disk_or_background_disqualifies_all_three_centers(self):
        values = np.zeros((3, 8, 2), dtype=float)
        disk = np.arange(8) < 5
        ring = ~disk
        values[1, :2] = np.nan
        self.assertIsNone(contrasts(values, disk, ring, min_ring=3))
        values[:] = 0
        values[1, -1] = np.nan
        self.assertIsNone(contrasts(values, disk, ring, min_ring=3))


if __name__ == "__main__":
    unittest.main()
