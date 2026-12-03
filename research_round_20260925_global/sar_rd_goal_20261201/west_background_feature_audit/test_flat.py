import unittest

import numpy as np
import shapely

from shore_shape import coast_distance, enclosure, flat_fraction


class StraightCoast(unittest.TestCase):
    def test_distance_and_area_for_a_straight_shore(self):
        land = shapely.box(-10000., -10000., 0., 10000.)
        points = np.array([[-500., 3.], [0., 0.], [500., -2.], [5000., 0.]])
        truth = np.array([-500., 0., 500., 5000.])
        measured = coast_distance(land, points)
        np.testing.assert_allclose(measured, truth)
        np.testing.assert_allclose(enclosure(land, points, measured, (1000., 2000.)),
                                   0., atol=2.e-5)
        self.assertEqual(flat_fraction(-2500., 1000.), 1.)
        self.assertEqual(flat_fraction(2500., 1000.), 0.)


if __name__ == "__main__":
    unittest.main()
