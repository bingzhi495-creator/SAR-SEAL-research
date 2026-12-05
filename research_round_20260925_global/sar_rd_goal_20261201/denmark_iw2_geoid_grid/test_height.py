"""Check the projection variants at an independently specified equatorial point."""

import unittest

import numpy as np

from height_grid import project_centers


class TestHeights(unittest.TestCase):
    def test_earth_fixed_projection_at_equator(self):
        centers = project_centers(np.array([0.0]), np.array([0.0]), np.array([34.0]))
        axis_offset = np.array([[34.0, 0.0, 0.0]])
        np.testing.assert_allclose(centers["geoid"] - centers["ellipsoid_zero"], axis_offset)
        np.testing.assert_allclose(centers["opposite"] - centers["ellipsoid_zero"], -axis_offset)
        np.testing.assert_array_equal(centers["ellipsoid_zero"], [[6_378_137.0, 0.0, 0.0]])

    def test_reject_nonfinite_height(self):
        with self.assertRaises(ValueError):
            project_centers(np.array([0.0]), np.array([0.0]), np.array([np.inf]))


if __name__ == "__main__":
    unittest.main()
