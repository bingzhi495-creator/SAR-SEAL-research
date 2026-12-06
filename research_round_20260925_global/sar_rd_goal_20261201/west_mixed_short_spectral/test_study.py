"""Check exact nested candidate support without reading radar archives."""

import unittest

import numpy as np

from study import initialize, paired_support, sample


class ValidGeometry:
    def valid(self, time, column):
        return (time >= 0) & (column >= 0)


class NestedWindows(unittest.TestCase):
    def test_raw_support_does_not_pad_short_windows(self):
        samples = np.full((140, 100), 2 + 3j, dtype=np.complex64)
        ids, full = sample(samples, ValidGeometry(), np.array([48, 70]), np.array([49, 49]), 128)
        short_ids, short = sample(samples, ValidGeometry(), np.array([48, 70]), np.array([49, 49]), 64)
        np.testing.assert_array_equal(ids, [1])
        np.testing.assert_array_equal(short_ids, [0, 1])
        np.testing.assert_array_equal(full[0, 32:96], short[1])

    def test_shared_domain_only_accepts_actual_nested_sample(self):
        frame = {'calls': np.empty((2, 3))}
        initialize(frame)
        frame['quality'][64][:] = 12
        frame['quality'][128][0] = 8
        payload = np.broadcast_to(np.arange(128)[:, None] + 2j, (128, 33)).astype(np.complex64)
        frame['window']['full128'][0] = payload
        frame['window']['full64'][:] = 999 + 3j
        frame['window']['same_chip64'][0] = payload[32:96]
        got = paired_support(frame)
        np.testing.assert_array_equal(got['paired64'], [True, False])
        np.testing.assert_array_equal(got['only64'], [False, True])
        frame['window']['same_chip64'][0, 0, 0] = -1
        with self.assertRaises(ValueError):
            paired_support(frame)


if __name__ == '__main__':
    unittest.main()
