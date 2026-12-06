import unittest

import numpy as np

from model import feature_sets


class ApertureFeatureTest(unittest.TestCase):
    def test_nested_windows_share_the_same_exact_brightness(self):
        rng = np.random.default_rng(124)
        wave = rng.normal(size=(128, 33)) + 1j * rng.normal(size=(128, 33))
        long = feature_sets(wave)
        short = feature_sets(wave[32:96])
        np.testing.assert_array_equal(long["brightness"], short["brightness"])
        for features in (long, short):
            self.assertEqual(set(features), {"brightness", "zero", "average"})
            self.assertEqual(features["zero"].shape, (9,))
            self.assertEqual(features["average"].shape, (9,))

    def test_incomplete_aperture_rejected(self):
        with self.assertRaises(ValueError):
            feature_sets(np.ones((63, 33), dtype=complex))


if __name__ == "__main__":
    unittest.main()
