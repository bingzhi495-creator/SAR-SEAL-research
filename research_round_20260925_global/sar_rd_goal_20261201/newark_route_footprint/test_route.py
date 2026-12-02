import unittest

import numpy as np
import shapely
from shapely.geometry import box

from route import Route, complete_prefixes


class FootprintTest(unittest.TestCase):
    def test_same_score_group_cannot_be_split_by_area_budget(self):
        np.testing.assert_array_equal(complete_prefixes([5., 4., 4., 2.]), [0, 1, 3, 4])
        xy = np.array([[0., 0.], [10., 0.], [30., 0.], [50., 0.]])
        route = Route(xy, 2., box(-5., -5., 60., 5.), lambda g: g.area)
        c, a = route.fixed_budget(2.5*route.area(1), complete_prefixes([5., 4., 4., 2.]))
        self.assertEqual(c, 1)
        self.assertAlmostEqual(a, route.area(1))

    def test_duplicates_union_once_and_domain_is_clipped(self):
        xy = np.array([[0., 0.], [0., 0.], [50., 50.]])
        route = Route(xy, 2., box(0., -5., 5., 5.), lambda g: g.area)
        self.assertAlmostEqual(route.area(1), np.pi*2., places=2)
        self.assertEqual(route.area(3), route.area(2))
        self.assertTrue(shapely.covers(route.geometry(3), shapely.Point(1., 0.)))
        self.assertFalse(shapely.covers(route.geometry(3), shapely.Point(-1., 0.)))


if __name__ == "__main__":
    unittest.main()
