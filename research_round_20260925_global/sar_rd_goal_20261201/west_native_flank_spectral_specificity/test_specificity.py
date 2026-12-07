import unittest

import numpy as np

from specificity import spectral_specificity


class SpecificityTest(unittest.TestCase):
    def test_sharp_true_and_half_prf_shifted_lines_with_equal_support(self):
        half_n = 32
        sample = np.tile(np.arange(half_n), 2)
        aligned = np.exp(2j * np.pi * 15 * sample[:, None] / 128) * np.ones((1, 33))
        shifted_center = aligned.copy()
        shifted_center[:, [11, 13, 15, 16, 17, 19, 21]] *= (-1.0) ** sample[:, None]
        result = spectral_specificity(np.stack((aligned, shifted_center)))
        self.assertGreater(result[0, 0], .2)
        self.assertTrue(np.isnan(result[0, 1]))
        self.assertTrue(np.isnan(result[1, 0]))
        self.assertGreater(result[1, 1], .2)
        np.testing.assert_allclose(spectral_specificity(4j * np.stack((aligned, shifted_center))), result)


if __name__ == "__main__":
    unittest.main()
