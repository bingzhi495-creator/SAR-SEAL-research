import unittest

import numpy as np

from model import feature_sets


class SmallWindowFeaturesTest(unittest.TestCase):
    def test_pulse_resolved_and_averaged_use_the_same_brightness(self):
        rng = np.random.default_rng(40)
        wave = rng.normal(size=(32,17)) + 1j*rng.normal(size=(32,17))
        score = feature_sets(wave)
        np.testing.assert_array_equal(score["brightness"], score["zero"][:1])
        np.testing.assert_array_equal(score["brightness"], score["average"][:1])
        self.assertEqual(score["zero"].size, score["average"].size)

    def test_pulse_shape_cannot_be_synthesized_by_padding(self):
        with self.assertRaises(ValueError):
            feature_sets(np.ones((31,17),dtype=complex))


if __name__ == "__main__":
    unittest.main()
