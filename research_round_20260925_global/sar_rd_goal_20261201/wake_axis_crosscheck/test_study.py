import unittest

import numpy as np

from study import intersect_range, select_axis


class GeometryTest(unittest.TestCase):
    def test_intersection_uses_measured_range_and_rejects_parallel_lines(self):
        n = np.array([.7, 0.])
        a = np.array([-.4, .3])
        u = np.array([.6, .8])
        pt = intersect_range(a, u, n)
        self.assertAlmostEqual(pt[0], 0.)
        self.assertAlmostEqual(pt[1], .8333333333333333)
        self.assertIsNone(intersect_range(a, np.array([0., 1.]), n))

    def test_recovers_a_line_offset_from_the_search_origin(self):
        g = np.arange(-2100., 2101., 20.)
        grid = np.stack(np.meshgrid(g, g), axis=-1)
        values = np.where(abs(grid[..., 1] - 160.) <= 26., -4., 0.)
        candidate = select_axis(grid, values, np.ones(values.shape, bool))
        self.assertEqual(candidate["degrees"], 0.)
        self.assertEqual(candidate["offset_m"], 160.)
        self.assertTrue(candidate["control_pass"])


if __name__ == "__main__":
    unittest.main()
