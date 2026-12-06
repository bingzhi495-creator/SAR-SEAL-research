import unittest

import numpy as np

from study import measure


class LineResidualTest(unittest.TestCase):
    def test_held_near_zero_projection_preserves_off_zero_response(self):
        pulses = np.arange(64)
        near = np.exp(2j * np.pi * pulses / 128)
        away = np.exp(2j * np.pi * pulses * .21875)
        floor = np.exp(2j * np.pi * pulses * .31)
        pair = np.tile(floor[None, :, None], (2, 1, 17))
        pair[0, :, 7:10] += 10 * near[:, None]
        pair[1, :, 7:10] += 10 * away[:, None]
        readings = measure(pair)
        self.assertLess(readings[1, 0], readings[0, 0] - 10)
        self.assertLess(readings[0, 3], readings[0, 0] - 10)
        np.testing.assert_allclose(readings, measure(pair * (3 + 4j)), atol=1e-10)
        np.testing.assert_allclose(readings, measure(np.concatenate((pair[:, 32:], pair[:, :32]), axis=1)), atol=1e-10)


if __name__ == "__main__":
    unittest.main()
