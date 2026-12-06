import unittest

import numpy as np

from study import measure


class StationaryMeasurement(unittest.TestCase):
    def test_stationary_and_offset_sources(self):
        t = np.arange(64)
        raw = np.ones((3, 64, 17), dtype=complex)
        for case, turns in enumerate((0., -.125, .125)):
            raw[case, :, 7:10] = (3 * np.exp(2j * np.pi * turns * t))[:, None]
        result = measure(raw)
        np.testing.assert_array_equal(result[:, :3].argmax(axis=1), [0, 1, 2])
        np.testing.assert_allclose(result[:, 3], 20 * np.log10(3))
        np.testing.assert_allclose(measure(raw * (2 + 1j)), result, atol=1e-10)

    def test_consistency_requires_two_halves(self):
        rng = np.random.default_rng(95)
        raw = rng.normal(size=(1, 64, 17)) + 1j * rng.normal(size=(1, 64, 17))
        raw[:, :32, 7:10] = 3
        before = measure(raw)
        raw[:, 32:, 7:10] = 3
        after = measure(raw)
        self.assertGreater(after[0, 0], before[0, 0])


if __name__ == '__main__':
    unittest.main()
