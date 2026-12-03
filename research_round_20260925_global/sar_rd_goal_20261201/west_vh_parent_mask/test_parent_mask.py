import unittest

import numpy as np

from parent_mask import complete_parent_rows


class ParentMaskTest(unittest.TestCase):
    def test_parent_line_mask_does_not_wrap_invalid_indices(self):
        rr = np.array([[1, 2], [1, -1], [1, 4], [0, 2], [1, 2]])
        cc = np.array([[2, 3], [2, 3], [2, 3], [2, 3], [0, 3]])
        first = np.array([-1, 1, 3, 0])
        last = np.array([-1, 2, 4, 8])
        got = complete_parent_rows(rr, cc, first, last)
        np.testing.assert_array_equal(got, [[True, True], [True, False], [True, False],
                                             [False, True], [False, True]])
