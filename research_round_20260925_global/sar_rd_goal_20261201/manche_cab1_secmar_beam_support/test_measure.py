import unittest

import numpy as np

from beam import choose_window


class BeamWindowTest(unittest.TestCase):
    def test_window_chooses_accumulated_support_and_earliest_peak(self):
        clearance = np.full(30,-1.)
        clearance[1:9]=.10
        clearance[10:18]=.27
        clearance[20:28]=.27
        continuity = np.ones(29,dtype=bool)
        continuity[12]=False
        self.assertEqual(choose_window(clearance,continuity,10,4),13)
        self.assertIsNone(choose_window(clearance-1,continuity,10,4))


if __name__ == "__main__":
    unittest.main()
