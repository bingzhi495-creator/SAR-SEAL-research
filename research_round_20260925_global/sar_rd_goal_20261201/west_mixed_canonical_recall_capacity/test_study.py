import unittest

from study import match_capacity


class CapacityTest(unittest.TestCase):
    def test_preserves_original_ship_when_augmenting(self):
        # The original ship leaves shared row 0 for row 1 so another ship can be matched.
        summary = match_capacity(((0, 1), (0,), ()), {0: 0}, [0, 1, 2], {0, 1, 2})
        self.assertEqual((summary['maximum'], summary['gained'], summary['original_matched_rows_witness']), (2, 1, 1))
        with self.assertRaises(ValueError):
            match_capacity(((0, 1), (0,), ()), {0: 0}, [1], {0, 1, 2})
