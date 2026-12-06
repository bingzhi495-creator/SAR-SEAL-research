import unittest
from study import identifier, fold_overlap, flag_kind


class Tests(unittest.TestCase):
    def test_same_acquisition_uses_overlap_and_datatake(self):
        a=identifier("S1A_IW_SLC__1SDV_20200127T143000_20200127T143025_031252_03AB7A_1D44")
        b=identifier("S1A_IW_RAW__0SDV_20200127T143020_20200127T143049_031252_03AB7A_0000.SAFE")
        c=identifier("S1A_IW_RAW__0SDV_20200127T143025_20200127T143049_031252_03AB7A_1111.SAFE")
        self.assertTrue(fold_overlap(a,b))
        self.assertFalse(fold_overlap(a,c))

    def test_unlabelled_and_malformed_sources_are_distinct(self):
        self.assertEqual(flag_kind(None), "missing")
        self.assertEqual(flag_kind("False"), "explicit_nonship")
        self.assertEqual(flag_kind("True"), "vessel")
        with self.assertRaises(ValueError):
            flag_kind("maybe")


if __name__=="__main__":
    unittest.main()
