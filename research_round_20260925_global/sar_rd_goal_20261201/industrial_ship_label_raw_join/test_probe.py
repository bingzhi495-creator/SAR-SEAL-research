import unittest
from shapely.geometry import box
from probe import annotate


class LabelPairTest(unittest.TestCase):
    def test_slice_and_footprint_both_needed(self):
        raw = "S1A_IW_RAW__0SDV_20200706T112010_20200706T112040_003456_0ABCDE_ABCD"
        overlaps = "S1A_IW_GRDH_1SDV_20200706T112020_20200706T112045_003456_0ABCDE_F012"
        neighboring = "S1A_IW_GRDH_1SDV_20200706T112001_20200706T112009_003456_0ABCDE_F012"
        tests = [(f"{overlaps};0;0", True), (f"{overlaps};3;3", True), (f"{neighboring};0;0", False)]
        result = annotate(tests, {raw:box(-1,-1,1,1)})
        self.assertEqual(result["same_datatake_pairs"], 3)
        self.assertEqual(result["same_datatake_time_overlapping_pairs"], 2)
        self.assertEqual(result["strict_same_time_and_space"], {"presence_1": 1})
        self.assertEqual(result["near_180s_same_datatake_and_space"], {"presence_1": 1, "presence_0": 1})


if __name__ == "__main__":
    unittest.main()
