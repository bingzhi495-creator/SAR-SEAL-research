import unittest

import numpy as np

from study import centered, rd_features


class ApertureTest(unittest.TestCase):
    def test_center_and_native_fft(self):
        row = np.arange(128)
        x = np.ones((128, 33), dtype=np.complex128)
        x[:, 16] = 8 * np.exp(2j * np.pi * row / 8)
        self.assertEqual(centered(x, 8)[0, 0], x[60, 0])
        self.assertEqual(centered(x, 8)[-1, 0], x[67, 0])
        for width in (8, 16, 32, 64, 128):
            scores, error = rd_features(centered(x, width))
            scaled, _ = rd_features(centered(x, width) * (3+2j))
            self.assertEqual(scores.shape, (4,))
            self.assertGreater(scores[0], scores[1])
            self.assertLess(error, 1e-12)
            np.testing.assert_allclose(scores, scaled, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
