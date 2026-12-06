"""Verify aperture selection stays in one physical waveform."""
import unittest

import numpy as np

from nested_flank import nested


class NestedTest(unittest.TestCase):
    def test_even_centered_slice(self):
        x = np.arange(128).reshape(1, 128, 1)
        same = nested(x, 128)
        self.assertIs(same, x)
        np.testing.assert_equal(nested(x, 64)[0, :, 0], np.arange(32, 96))
        np.testing.assert_equal(nested(x, 32)[0, :, 0], np.arange(48, 80))

    def test_shorter_than_cap_preserves_original(self):
        x = np.arange(16).reshape(1, 16, 1)
        self.assertIs(nested(x, 32), x)


if __name__ == "__main__":
    unittest.main()
