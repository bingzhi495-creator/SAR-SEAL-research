import unittest
import numpy as np
from reconstruct import valid_native, replace_winners


class EchoProjectionTests(unittest.TestCase):
    def test_requires_both_real_channels_only(self):
        geom = np.array([[True, True], [True, False]])
        vh = np.array([[2., 2.], [0., 2.]])
        vv = np.array([[1., 0.], [1., 2.]])
        np.testing.assert_array_equal(valid_native(geom, vh, vv), [[True, False], [False, False]])

    def test_overlaps_keep_complete_pair_and_stable_ties(self):
        target = np.zeros((2, 3, 3), dtype=np.int16)
        idx = np.array([0, 1])
        replace_winners(target, idx, idx, np.array([10, 10]), [[-3, -6], [-5, -7]])
        replace_winners(target, idx, idx, np.array([10, 12]), [[-9, -9], [-1, -2]])
        np.testing.assert_array_equal(target[idx, idx], [[10,-3,-6],[12,-1,-2]])
        self.assertEqual(np.count_nonzero(target[:,:,0]), 2)


if __name__ == "__main__":
    unittest.main()
