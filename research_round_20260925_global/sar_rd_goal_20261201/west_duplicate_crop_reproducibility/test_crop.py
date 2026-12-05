import unittest
import numpy as np
from study import keep_two, design


class CropTest(unittest.TestCase):
    def test_margin_tie_keeps_first_and_support(self):
        score = np.full((3, 2), -np.inf)
        records = np.full((3, 2, 4), np.nan)
        for row, score_new, tag in ((0, 8., 1), (0, 2., 2), (0, 8., 3), (1, 4., 4), (0, 9., 5)):
            keep_two(score, records, np.array([row]), np.array([score_new]), np.full((1, 4), tag))
        np.testing.assert_equal(score, [[9., 8.], [4., -np.inf], [-np.inf, -np.inf]])
        np.testing.assert_equal(records[0, :, 0], [5, 1])

    def test_control_changes_second_crop_only(self):
        records = np.array([[[1., 9., 4., 0.], [3., 8., 2., 6.]]])
        np.testing.assert_equal(design(np.array([1.]), records, 0.), [[1., 1., 4., 2., 4.]])


if __name__ == "__main__":
    unittest.main()
