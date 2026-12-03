import unittest

import numpy as np

from lock_views import angular
from optical_score import ordered_match


class StaticChecks(unittest.TestCase):
    def test_an_ambiguous_peak_cannot_cover_either_anchor(self):
        dist=np.array([[1.,21.],[2.,1.]])
        self.assertEqual(ordered_match(dist,np.array([False,True]),50.),[(1,1)])

    def test_hull_and_structure_do_not_share_a_candidate(self):
        dist=np.array([[3.,20.],[2.,60.]])
        self.assertEqual(ordered_match(dist,np.array([True,True]),50.),[(0,1),(1,0)])

    def test_common_radial_height_does_not_change_horizontal_angle(self):
        r=np.array([6370000.,0.,0.])
        a=r+[800000.,10000.,0.]
        b=r+[500000.,0.,10000.]
        self.assertAlmostEqual(angular(a,b,r)["local_horizontal_look_angle_deg"],90.)


if __name__ == "__main__":
    unittest.main()

