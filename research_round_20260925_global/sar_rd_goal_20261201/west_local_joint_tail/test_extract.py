"""Controlled tests for co-exceedance and shared support."""
import unittest

import numpy as np

from extract import describe, MIN_VALID


class JointTailTest(unittest.TestCase):
    def test_common_marginal_and_dependence_control(self):
        shape = (33, 33)
        yy, xx = np.indices(shape)
        field = np.stack((xx.astype(float), xx.astype(float)))
        features, supported, counts, overlap = describe(
            np.ones(shape, bool), field, np.array([[16, 16]]),
            np.array([[51, 61]]), "20200724")
        self.assertTrue(supported[0])
        self.assertEqual(len(set(tuple(x) for x in features[0, :, :2])), 1)
        np.testing.assert_allclose(features[0, 0, 2:], features[0, 1, 2:])
        self.assertTrue(np.all(overlap[0, :, 0] > overlap[0, :, 1]))
        self.assertTrue(np.all(counts[0] >= MIN_VALID))

    def test_scarce_support_has_exact_fallback(self):
        field = np.ones((2, 33, 33))
        mask = np.zeros((33, 33), bool)
        mask[16, 16] = True
        features, supported, _, _ = describe(
            mask, field, np.array([[16, 16]]), np.array([[51, 61]]), "20200724")
        self.assertFalse(supported[0])
        np.testing.assert_array_equal(features, np.zeros((1, 3, 4)))


    def test_relaxation_changes_tails_without_moving_original_centers(self):
        yy, xx = np.indices((33, 33))
        field = np.stack((xx.astype(float), xx.astype(float)))
        field[:, 16, 16] = 33.
        kwargs = (np.ones((33, 33), bool), field, np.array([[16, 16]]),
                  np.array([[51, 61]]), "20200724")
        original, measured, support, count = describe(*kwargs)
        relaxed, keep, support_relaxed, count_relaxed = describe(*kwargs, relax=.5)
        np.testing.assert_array_equal(original[:, :, :2], relaxed[:, :, :2])
        np.testing.assert_array_equal(measured, keep)
        np.testing.assert_array_equal(support, support_relaxed)
        self.assertGreater(count_relaxed[0, 1, 0], count[0, 1, 0])


if __name__ == "__main__":
    unittest.main()

