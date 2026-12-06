import unittest

import numpy as np

from study import align_scores


class AlignmentTest(unittest.TestCase):
    def test_scene_middle_ranks_preserve_measured_order_and_missingness(self):
        a = np.column_stack((np.arange(20.), np.full(20, np.nan)))
        scores = np.vstack((a, a + np.array([100., 0.])))
        date = np.repeat(("a", "b"), 20)
        keys = [0] * len(scores)
        calibrated, counts = align_scores(scores, date, keys, other=False)
        broken, _ = align_scores(scores, date, keys, other=True)
        np.testing.assert_array_equal(calibrated[:20, 0], calibrated[20:, 0])
        np.testing.assert_array_equal(np.isfinite(calibrated), np.isfinite(scores))
        np.testing.assert_array_equal(calibrated[:, 1], scores[:, 1])
        self.assertTrue((np.diff(broken[:20, 0]) > 0).all())
        self.assertTrue((np.diff(broken[20:, 0]) > 0).all())
        self.assertFalse(np.allclose(broken[:20, 0], broken[20:, 0]))
        self.assertEqual(counts["transformed_axis_blocks"], 1)
