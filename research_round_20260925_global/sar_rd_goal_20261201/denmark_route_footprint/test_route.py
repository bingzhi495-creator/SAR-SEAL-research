import unittest

import numpy as np
from shapely.geometry import box

from route_footprint import candidate_rank, footprint, ordered_union


class RouteTest(unittest.TestCase):
    def test_two_candidates_can_cover_two_references_in_one_window(self):
        rows = np.asarray([[1, 0, 0], [1, 3, 0], [2, 0, 0], [1, -3, -3]])
        refs = {1: {1: [1, 0]}, 2: {1: [0, 1], 2: [0, 0]}, 3: {2: [0, 0]}, 4: {3: [0, 0]}}
        np.testing.assert_array_equal(candidate_rank(rows, refs, 1), [1, 1, 3, len(rows)+1])

    def test_overlap_clipped_continuous_area_and_duplicate_burst_work(self):
        bank = np.asarray([[1, 0, 0], [2, 0, 0]])
        xy = np.asarray([[0., 0.], [0.5, 0.], [2., 0.]])
        cores = {1: xy, 2: xy}
        domains = {1: box(0, -3, 3, 3), 2: box(0, -3, 3, 3)}
        result = footprint(bank, 1, domains, cores)
        self.assertEqual(result["selected_native_centers"], 4)
        self.assertEqual(result["active_bursts"], 2)
        self.assertAlmostEqual(result["ground_union_km2"] * 1e6, np.pi / 2, places=2)
        self.assertAlmostEqual(result["burst_areas_summed_km2"], 2*result["ground_union_km2"])

    def test_balanced_union_deduplicates_coordinates_within_burst(self):
        a = np.asarray([[2, 1, 1], [2, 2, 2], [2, 4, 4]])
        b = np.asarray([[2, 1, 1], [3, 2, 2]])
        want = np.asarray([[2, 1, 1], [2, 2, 2], [3, 2, 2], [2, 4, 4]])
        np.testing.assert_array_equal(ordered_union(a, b), want)


if __name__ == "__main__":
    unittest.main()
