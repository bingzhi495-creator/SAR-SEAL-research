"""Guard unit tests for equal background and time-half alignment."""
import unittest

import numpy as np

from adaptive import aperture_features, column_contrast, combine_half


class Scores(unittest.TestCase):
    def test_half_windows_require_matching_range(self):
        a = np.array([[0., 0., 0., 0., 9., 0., 0., 0., 0.]])
        b = a.copy()
        same, shifted = combine_half(a, b)
        np.testing.assert_array_equal(same, [9])
        np.testing.assert_array_equal(shifted, [0])

    def test_uniform_linear_power_has_equal_range_contrast(self):
        # Coherent pulse tones make the spectrum nonuniform along frequency,
        # but a uniform range field has the same per-column contrast.
        a = np.ones((2, 64, 17), dtype=np.complex64)
        got = column_contrast(a)
        np.testing.assert_allclose(got, np.repeat(got[:, :1], 17, axis=1))
        features = aperture_features(a)
        self.assertEqual(features.shape, (2, 4))
        np.testing.assert_allclose(features[:, 0], features[:, 1])
        np.testing.assert_allclose(features[:, 2], features[:, 3])


if __name__ == "__main__":
    unittest.main()
