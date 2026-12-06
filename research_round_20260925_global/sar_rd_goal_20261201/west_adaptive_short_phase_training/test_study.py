import unittest

import numpy as np

from study import measured_features


class ShortNativeFeaturesTest(unittest.TestCase):
    def test_complex_coherence_and_shifts_keep_controls_matched(self):
        x = np.array([2, 1, 3, -1, 2j, 1, 3j, .6])
        side = np.array([1, 3j, .5, 2, -.2j, 3, -1j, 1])
        frame = np.column_stack((side, 3*x, 3*x, 3*x, side[::-1]))
        z = measured_features(frame[None])
        self.assertEqual(z.shape, (1, 5))
        self.assertGreater(z[0, 2], z[0, 3] + .35)
        np.testing.assert_allclose(z, measured_features(frame[None] * (2 + 8j)), atol=1e-10)
        np.testing.assert_allclose(z, measured_features(np.tile(frame, (8, 1))[None]), atol=1e-10)

    def test_incomplete_echoes_do_not_return_features(self):
        with self.assertRaisesRegex(ValueError, "complete"):
            measured_features(np.ones((1, 6, 5)))
        invalid = np.zeros((1, 8, 5), dtype=complex)
        invalid[:, 2, 2] = 2
        self.assertTrue(np.isnan(measured_features(invalid)).all())


if __name__ == "__main__":
    unittest.main()
