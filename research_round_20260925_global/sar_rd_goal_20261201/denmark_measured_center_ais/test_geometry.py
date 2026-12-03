import unittest

import numpy as np

from geometry import eligible, one_to_one, track_position


class GeometryChecks(unittest.TestCase):
    def test_connected_measured_centers_distinguish_near_edge(self):
        data = np.array([[0.,0.],[0.,120.],[120.,0.],[120.,120.],[480.,0.],[480.,120.]])
        hits, distances = eligible([data], np.array([[60.,60.],[-40.,40.],[300.,60.]]))
        np.testing.assert_array_equal(hits, [True, False, False])
        self.assertLess(distances[1], 60)
        self.assertGreater(distances[2], 180)

    def test_reports_need_both_sides_and_unique_positions(self):
        timed = {0.:{(0.,0.)},10.:{(2.,4.)},20.:{(3.,3.),(4.,4.)}}
        self.assertEqual(track_position(timed, 5., 10.)[0], (1.,2.))
        self.assertEqual(track_position(timed, 5., 4.)[1], "missing")
        self.assertEqual(track_position(timed, 15., 10.)[1], "ambiguous")

    def test_two_candidates_cannot_claim_the_same_boat(self):
        calls = np.array([[7.,0.,0.],[7.,5.,3.],[10.,0.,0.]])
        refs = {"A":{7:(3.,0.)},"B":{7:(101.,0.)}}
        self.assertEqual(one_to_one(calls,refs,20.)["matches"],1)
        self.assertEqual(one_to_one(calls,refs,100.)["matches"],2)


if __name__ == "__main__":
    unittest.main()

