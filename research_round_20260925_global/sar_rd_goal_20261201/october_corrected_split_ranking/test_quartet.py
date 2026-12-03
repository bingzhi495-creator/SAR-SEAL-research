"""Check the window cardinality and cross-half pulse separation."""
import unittest
from unittest.mock import patch

import numpy as np

from split_rank import INDICES, select_quartets, check_lattice, split_power


class ApertureTest(unittest.TestCase):
    def test_independent_ends_in_native_pulse_indices(self):
        indices = np.arange(1410)
        times = np.rint(indices * .000593 * 65536.) / 65536.
        starts = np.arange(85) * 16
        centres = (times[starts]+times[starts+63])/2
        check_lattice(centres, times, indices)
        starts = 16 * INDICES
        self.assertTrue(np.all(starts[:-1] + 63 < starts[1:]))
        indices[84:] += 1
        with self.assertRaises(ValueError):
            check_lattice(centres, times, indices)

    def test_near_and_far_points_follow_their_own_anchor(self):
        times = np.arange(8)
        spectrum = np.broadcast_to((times + 1)[:, None, None], (8, 2, 2180))
        anchors = np.array([[0.] * 4 + [50.] * 4, [50.] * 4 + [0.] * 4])
        points = np.zeros((4, 2, 3))
        points[:, :, 0] = [450., 1700.]

        def geometry_columns(locations, centers, *_):
            cols = np.broadcast_to(locations[:, 0, None], (len(locations), len(centers)))
            return cols, np.zeros_like(cols)

        with patch("split_rank.geometry", geometry_columns):
            values, complete, _ = split_power(
                points, spectrum, times, {"carrier_hz": 1., "fs": 1., "physical_range_origin_s": 0.},
                None, anchors, 0.001, 0., np.ones(2),
            )
        np.testing.assert_array_equal(complete, [True, True])
        np.testing.assert_allclose(values[0], [2.5, 6.5])

    def test_shared_contiguous_support_and_no_partial_fallback(self):
        valid = np.array([[1,1,1,0,1,1,1,1], [1,0,1,0,1,0,1,0], [1,1,1,1,1,1,1,1]], dtype=bool)
        distance = np.array([[1.,1.,1.,1.,8.,8.,8.,8.],[1.]*8,[2.]*8])
        a,b = select_quartets(valid,distance)
        np.testing.assert_array_equal(a, [4,0,0])
        np.testing.assert_array_equal(b, [True,False,True])


if __name__=="__main__":
    unittest.main()
