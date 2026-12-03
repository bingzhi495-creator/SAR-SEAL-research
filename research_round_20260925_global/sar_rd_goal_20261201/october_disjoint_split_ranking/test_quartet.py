"""Check the window cardinality and cross-half pulse separation."""
import unittest

import numpy as np

from split_rank import INDICES, select_quartets, check_lattice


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

    def test_shared_contiguous_support_and_no_partial_fallback(self):
        valid = np.array([[1,1,1,0,1,1,1,1], [1,0,1,0,1,0,1,0], [1,1,1,1,1,1,1,1]], dtype=bool)
        distance = np.array([[1.,1.,1.,1.,8.,8.,8.,8.],[1.]*8,[2.]*8])
        a,b = select_quartets(valid,distance)
        np.testing.assert_array_equal(a, [4,0,0])
        np.testing.assert_array_equal(b, [True,False,True])


if __name__=="__main__":
    unittest.main()
