import unittest

import numpy as np

from study import context_masks


class RowContextTest(unittest.TestCase):
    def test_three_aligned_members_require_common_ocean_support(self):
        raw = np.array([[0, 0], [-4, 0], [4, 0], [0, 8]])
        support = {(x, y) for x in range(-10, 11) for y in range(-10, 17)}
        selected = context_masks(raw, support)
        self.assertTrue(selected["real"][0])
        self.assertFalse(selected["rotated_minus"][0])
        self.assertFalse(selected["rotated_plus"][0])
        reduced = context_masks(raw, support - {(-4, 0)})
        self.assertFalse(reduced["eligible"][0])
        self.assertFalse(reduced["real"][0])
