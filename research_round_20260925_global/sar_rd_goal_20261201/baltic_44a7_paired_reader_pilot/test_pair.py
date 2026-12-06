import unittest

import numpy as np

from study import assignments, pixel_position


class TestBlindReview(unittest.TestCase):
    def test_maximum_cardinality_precedes_minimum_pair_distance(self):
        distance = np.array([[49., 51.], [10., 40.]])
        self.assertEqual(assignments(distance, 50), {0: 0, 1: 1})
        self.assertEqual(assignments(distance, 40), {1: 0})

    def test_tile_projection_uses_pixel_centers_and_north_up(self):
        tile = {"grid_x": 2, "grid_y": 1}
        self.assertEqual(pixel_position(tile, 0, 0), (8006.25, 7993.75))
        self.assertEqual(pixel_position(tile, 319, 319), (11993.75, 4006.25))


if __name__ == "__main__":
    unittest.main()
