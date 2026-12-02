"""The conditional permutation preserves each stratum and never reuses the current row."""
import unittest

import numpy as np

from teacher import conditional_permutation


class TeacherControl(unittest.TestCase):
    def test_shuffle_changes_pairing_and_preserves_group_target_multiset(self):
        block = np.array([[0, 0], [0, 0], [0, 0], [1, 0], [1, 0], [2, 1]])
        source = conditional_permutation(block, 233)
        np.testing.assert_array_equal(np.sort(source[:3]), [0, 1, 2])
        np.testing.assert_array_equal(source[3:5], [4, 3])
        self.assertEqual(source[-1], -1)
        self.assertFalse(np.any(source == np.arange(len(source))))


if __name__ == "__main__":
    unittest.main()
