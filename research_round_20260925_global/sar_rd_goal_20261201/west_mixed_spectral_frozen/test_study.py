"""Check raw spectral support and exact centered sample preservation."""

import unittest

import numpy as np

from study import sample


class FullWindow(unittest.TestCase):
    def test_refuse_short_window_and_retain_integer_center(self):
        class Geometry:
            def valid(self, pulse, distance):
                return (pulse < 150) & (distance < 500)

        measured = (np.arange(192 * 512).reshape(192, 512) + 1j).astype(np.complex64)
        ids, values = sample(measured, Geometry(), np.array([64, 40, 105, 84]), np.array([25, 25, 25, 8]))
        np.testing.assert_array_equal(ids, [0])
        np.testing.assert_array_equal(values[0], measured[:128, 9:42])

    def test_empty_measured_row_or_column_rejects_whole_window(self):
        class Geometry:
            def valid(self, pulse, distance):
                return (pulse >= 0) & (distance >= 0)

        measured = np.ones((128, 512), dtype=np.complex64)
        measured[:, 20] = 0
        ids, values = sample(measured, Geometry(), np.array([64, 64]), np.array([31, 160]))
        np.testing.assert_array_equal(ids, [1])
        np.testing.assert_array_equal(values, np.ones((1, 128, 33), dtype=np.complex64))


if __name__ == '__main__':
    unittest.main()
