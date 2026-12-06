import unittest

from model import group_training_rows


class AcquisitionIsolationTest(unittest.TestCase):
    def test_all_products_from_both_test_acquisitions_are_removed(self):
        keys = ["S1A_IW_SLC__1SDV_20200824T052155_20200824T052225_034044_03F3B6_EA99",
                "S1A_IW_SLC__1SDV_20200824T052151_20200824T052227_034044_03F3B6_ABCD",
                "S1A_IW_SLC__1SDV_20200910T053004_20200910T053034_034292_03FC65_1F7A",
                "S1A_IW_SLC__1SDV_20200724T053002_20200724T053032_033592_03E4A8_F5D5"]
        kept, removed = group_training_rows([(name, "1", n % 2, {}) for n, name in enumerate(keys)])
        self.assertEqual(list(kept), [("S1A", "033592", "03E4A8", "20200724")])
        self.assertEqual(sum(map(len, removed.values())), 3)


if __name__ == "__main__":
    unittest.main()
