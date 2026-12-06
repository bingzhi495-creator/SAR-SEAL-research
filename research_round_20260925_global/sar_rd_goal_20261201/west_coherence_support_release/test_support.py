"""Exercise fixed support release and same-map placebo on known cases."""
import unittest

import numpy as np

from study import extended_masks


class SupportReleaseTest(unittest.TestCase):
    def test_only_uncovered_rows_enter_and_missing_values_stay_intact(self):
        # Covered and flagged, covered but clean, out of domain, real only,
        # east only, and both missing.
        curve=np.array([[[50]*4,[52]*4],[[12]*4,[52]*4],[[52]*4,[53]*4],
                        [[52]*4,[0]*4],[[0]*4,[53]*4],[[0]*4,[0]*4]])
        east=np.array([True,True,False,True,True,False])
        reasons, mask=extended_masks(curve,east)
        self.assertEqual(reasons["old_shared"].tolist(),[True,True,False,False,False,False])
        self.assertEqual(reasons["added_paired_map"].tolist(),[False,False,True,False,False,False])
        self.assertEqual(mask["released_true"].tolist(),[False,False,True,True,False,False])
        self.assertEqual(mask["paired_true"].tolist(),[False,False,True,False,False,False])
        self.assertEqual(mask["paired_east"].tolist(),[False,False,True,False,False,False])

    def test_high_short_coherence_cannot_substitute_for_long_coherence(self):
        m, v=extended_masks(np.array([[[90,50,50,50],[52,50,44,56]]]),np.array([False]))
        self.assertTrue(m["added_paired_map"][0])
        self.assertFalse(v["released_true"][0])
        self.assertTrue(v["paired_east"][0])


if __name__=="__main__":
    unittest.main()
