"""Verify deterministic relative Doppler controls and strict half-window support."""
import unittest

import numpy as np

from study import CENTER, FAR, NEAR, crop, measure


class RelativeDopplerTests(unittest.TestCase):
    def test_half_window_relative_frequency_and_common_shift(self):
        frequencies = np.zeros((2, 17))
        frequencies[:, CENTER] = [[2 / 32], [3 / 32]]
        frequencies[:, NEAR] = [[1 / 32], [2 / 32]]
        frequencies[:, FAR] = [[-1 / 32], [1 / 32]]
        time = np.arange(64).reshape(2, 32)
        signal = np.exp(2j * np.pi * time[:, :, None] * frequencies[:, None, :]).reshape(1, 64, 17)
        found, coherence = measure(signal)
        np.testing.assert_allclose(found, [[[2, 3], [1, 1], [3, 2]]], atol=1.e-12)
        adjusted, _ = measure(signal * np.exp(2j * np.pi * (4 / 32) * np.arange(64))[None, :, None])
        np.testing.assert_allclose(adjusted, [[[6, 7], [1, 1], [3, 2]]], atol=1.e-12)
        np.testing.assert_allclose(coherence, [1.])

    def test_crop_interpolates_inside_parent_and_preserves_real_halves(self):
        class Geometry:
            burst_row = 1
            first_sample = 1
            first_valid = np.zeros(100, dtype=int)
            last_valid = np.full(100, 511)

            @staticmethod
            def focused(time, distance):
                return time, distance

        class Params(tuple):
            pass

        def coordinates(_, time, row, col):
            return col + np.zeros_like(time), np.zeros_like(col), np.zeros_like(col)

        source = np.broadcast_to(np.arange(512) + 1j, (100, 512))
        query = np.array([[50, 20, 100.5], [10, 20, 100.5], [50, 20, 3.5]])
        ids, out = crop(source, Params((Geometry(),)), query, 64, coordinates)
        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_allclose(out[0, :, 8], 100.5 + 1j)


if __name__ == '__main__':
    unittest.main()
