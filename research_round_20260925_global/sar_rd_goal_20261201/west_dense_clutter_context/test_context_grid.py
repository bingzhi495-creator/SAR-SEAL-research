import unittest
import numpy as np
from context_grid import tile_counts, ring_statistics, stratified_shuffle


class ContextTests(unittest.TestCase):
    def test_sparse_tile_counts_keep_absolute_bins_and_validity(self):
        scores = np.array([[-2., 4., 1., 0.], [3., -1., -3., 2.]])
        valid = np.array([[True, False, True, True], [True, True, True, False]])
        counts = tile_counts(scores, valid, 9, 8, (-2., 1.))
        expected = {(0, 0): [1, 1, 0], (0, 1): [2, 2, 1],
                    (1, 0): [2, 2, 1], (1, 1): [1, 0, 0]}
        self.assertEqual({tuple(rc): v.tolist() for rc, v in zip(*counts)}, expected)

    def test_no_support_retains_every_candidate(self):
        def invalid(*args):
            self.fail("no shuffle should be requested from an empty stratum")

        x = np.full((3, 7), 0.)
        order, fixed = stratified_shuffle(x, np.zeros(3, bool), "late", "sub", 271, invalid)
        np.testing.assert_array_equal(order, np.arange(3))
        self.assertEqual(fixed, 0)

    def test_ring_excludes_center_and_handles_unsupported_boundary(self):
        plane = np.zeros((3, 32, 32), dtype=np.int64)
        plane[:, 15, 15] = (100, 100, 100)
        plane[:, 15, 22] = (35, 20, 11)
        plane[:, 31, 31] = (24, 5, 1)
        plane[:, 31, 15] = (50, 20, 10)
        got, ideal = ring_statistics(plane, np.array([[15, 15], [15, 22]]), ((6, 12), (12, 18)))
        np.testing.assert_array_equal(got[0], [[35, 20, 11], [50, 20, 10]])
        self.assertTrue((ideal > got.max()).all())


if __name__ == "__main__":
    unittest.main()
