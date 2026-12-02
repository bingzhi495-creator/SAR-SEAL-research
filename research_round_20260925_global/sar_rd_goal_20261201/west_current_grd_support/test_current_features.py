"""Synthetic checks for the single-pass GRD measurement."""
import unittest

import numpy as np

from current_features import measure_current


def offsets_for_test():
    outer = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    directions = np.column_stack((np.cos(outer), np.sin(outer)))
    disk = [(x, y) for y in range(-160, 161, 20) for x in range(-160, 161, 20)
            if x * x + y * y <= 160 * 160]
    return np.vstack((disk, *(radius * directions for radius in (240, 300, 360))))


class CurrentFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.offsets = offsets_for_test()
        self.index = {tuple(p): i for i, p in enumerate(self.offsets)}

    def test_flat_scene_and_gain_normalization(self):
        db = np.full((2, len(self.offsets)), 11.)
        db[1] += 19
        result = measure_current(db, self.offsets)
        for name in ("peak_db", "center_db", "background_iqr_db", "island_cells",
                     "island_fraction", "compactness"):
            np.testing.assert_array_equal(result[name], [0, 0])
        np.testing.assert_array_equal(result["ready"], [True, True])

    def test_three_location_windows_translate_identically(self):
        db = np.zeros((4, len(self.offsets)))
        for row, anchor in enumerate((0, 100, -100)):
            db[row, self.index[anchor, 0]] = 13.
            db[row, self.index[anchor, 20]] = 8.
        db[3, self.index[120, 0]] = np.nan
        db[3, self.index[-100, 20]] = np.nan
        result = measure_current(db, self.offsets)
        np.testing.assert_array_equal(result["ready"], [True] * 4)
        np.testing.assert_array_equal(result["pair_ready"], [True] * 3 + [False])
        for col, window in enumerate(("local", "east", "west")):
            expected = np.eye(3)[col] * 13.
            np.testing.assert_array_equal(result[f"{window}_peak_db"][:3], expected)
            self.assertTrue(np.isnan(result[f"{window}_peak_db"][3]))
            self.assertEqual(result[f"{window}_island_fraction"][col], 1.)

    def test_equal_peak_and_bright_cell_count_can_have_distinct_islands(self):
        db = np.zeros((2, len(self.offsets)))
        db[:, self.index[0, 0]] = 12.
        for row, bright in enumerate(((20, 40, 60, 80), (20, 40, 80, 100))):
            for x in bright:
                db[row, self.index[x, 0]] = 8.
        db[1] += 14.
        result = measure_current(db, self.offsets)
        np.testing.assert_array_equal(result["peak_db"], [12., 12.])
        np.testing.assert_array_equal(result["center_db"], [12., 12.])
        np.testing.assert_array_equal(result["island_cells"], [5, 3])
        np.testing.assert_allclose(result["island_fraction"], [1., .6])
        self.assertLess(result["compactness"][0], result["compactness"][1])
        self.assertEqual(result["compactness"][1], 1.)

    def test_missing_origin_disables_global_and_paired_features(self):
        db = np.zeros((1, len(self.offsets)))
        db[0, self.index[0, 0]] = np.nan
        result = measure_current(db, self.offsets)
        self.assertGreater(result["disk_fraction"][0], .9)
        self.assertFalse(result["ready"][0])
        self.assertFalse(result["pair_ready"][0])
        self.assertTrue(np.isnan(result["peak_db"][0]))
        self.assertTrue(np.isnan(result["east_peak_db"][0]))


if __name__ == "__main__":
    unittest.main()
