from unittest import TestCase

import numpy as np

from study import append_readout


class FrozenScoreAxis(TestCase):
    def test_works_with_partial_physical_support_and_does_not_fill_old_missing_values(self):
        table = np.array([[.2, np.nan], [.3, .1], [.1, .2]])
        axes = (0, 1)
        keep = np.array([True, False, True])
        scores = np.array([.4, .1, .3])
        augmented, selected = append_readout(table[keep], axes, scores[keep])
        np.testing.assert_array_equal(augmented[:, :2], table[keep])
        np.testing.assert_array_equal(augmented[:, 2], [.4, .3])
        self.assertEqual(selected, (0, 1, 2))

    def test_rejects_incomplete_or_wrong_size_readout(self):
        for x in (np.array([1., np.nan]), np.array([1.]), np.array([[1.], [2.]])):
            with self.subTest(x=x), self.assertRaises(ValueError):
                append_readout(np.array([[.4], [.3]]), (0,), x)
