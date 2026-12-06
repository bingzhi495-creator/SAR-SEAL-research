import unittest
import numpy as np
from study import compare_peak

class FixedPeakTest(unittest.TestCase):
    def test_seed_is_never_refit_for_exact_held_readout(self):
        v=np.full((3,11,17,9),1.)
        v[1,0,8,4]=10.
        v[0,0,10,5]=20.
        v[2,0,7,3]=21.
        result=compare_peak(v)
        self.assertEqual(result["central_seed"]["target_beats_water_max"],[1,0])
        self.assertEqual(result["held_exact"]["target_beats_water_max"],[0,0])
        self.assertEqual(result["held_neighborhood"]["target_beats_water_max"],[1,0])
