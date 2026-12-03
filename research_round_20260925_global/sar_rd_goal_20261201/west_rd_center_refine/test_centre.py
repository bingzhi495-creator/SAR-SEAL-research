"""Check symmetric support, direction reversal and a bounded destination."""
import unittest
import numpy as np

from centre import directional, snap


class CentreTests(unittest.TestCase):
    def test_mirroring_changes_direction_and_keeps_magnitude(self):
        patch = np.zeros((1,2,5,5))
        patch[:,:,2,3] = 3.
        mask = np.ones((1,5,5), bool)
        x, _ = directional(patch, mask)
        y, _ = directional(patch[:,:,::-1,::-1], mask[:,::-1,::-1])
        np.testing.assert_allclose(x,-y,atol=1e-15)
        self.assertTrue((x[:,:,1] > 0).all())

    def test_nearest_observed_cell_only(self):
        patch = np.zeros((1,2,5,5))
        mask = np.ones((1,5,5), bool)
        mask[:,2,4] = False
        _, choice = directional(patch,mask)
        shift = snap(np.array([[0.,100.]]),choice)
        np.testing.assert_array_equal(shift,[[0,1]])
        np.testing.assert_array_equal(snap(np.zeros((1,2)),choice),[[0,0]])


if __name__ == "__main__":
    unittest.main()