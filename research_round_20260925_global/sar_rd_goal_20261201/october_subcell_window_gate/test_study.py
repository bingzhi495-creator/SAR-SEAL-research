import unittest

import numpy as np

from study import window_fields


class TestRealPointWindows(unittest.TestCase):
    def test_preserves_four_positions_and_moves_selection_only(self):
        # Same 85 frames. Range values at the four subpoints differ by powers of ten.
        power = np.tile(np.arange(1, 86)[:, None, None], (1, 4, 6)).astype(float)
        power *= 10.0 ** np.arange(6)[None, None, :]
        xyz = np.zeros((4, 2, 3))
        xyz[:, 0, 0] = (0, 1, 2, 3)
        xyz[:, 1, 0] = (0, 1, 2, 4)
        clock = {"centres_s": list(range(85)), "pri_s": 1., "rank_swst_s": 0.}
        config = {"physical_range_origin_s": 0., "fs": 1., "carrier_hz": 1.}

        def project(points, times, origin, orbit, carrier):
            cols = np.broadcast_to(points[:, :1], (len(points), len(times)))
            return cols, np.broadcast_to(times / 100., cols.shape)

        anchor = np.vstack((np.zeros(81), np.full(81, .8)))
        fields, support = window_fields(xyz, power, clock, config, None, (None, anchor), (2.5, 2.5), project)
        scaling = 10.0 ** xyz[:, :, 0]
        np.testing.assert_allclose(fields["all85"], 43 * scaling)
        np.testing.assert_allclose(fields["anchored16"], np.where(xyz[:, :, 0] < 2.5, 10.5, 75.5) * scaling)
        np.testing.assert_allclose(fields["anchored_plus_prf"], 75.5 * scaling)
        np.testing.assert_array_equal(fields["empirical16"], fields["all85"])
        self.assertEqual(support, {"original_subpoints": 8, "common_fewer_than_16": 0,
                                   "common_no_range_support": 0})


if __name__ == "__main__":
    unittest.main()
