"""Distinguish independent-axis support, mask failure and real waveform holes."""

import unittest

import numpy as np

from study import crop_stage, reasons


class Geometry:
    burst_row = 1
    first_sample = 1
    first_valid = np.zeros(130, dtype=int)
    last_valid = np.full(130, 75, dtype=int)

    def focused(self, t, x):
        return np.asarray(t), np.asarray(x)

    def valid(self, t, x):
        return (t >= 0) & (t < 128) & (x >= 0) & (x <= 75)


class MissingSupport(unittest.TestCase):
    def test_independent_axis_failures_and_parent_mask(self):
        raw = np.ones((128, 80), dtype=np.complex64)
        got = crop_stage(raw, Geometry(), np.array([4, 50, 50, 60]), np.array([30, 5, 70, 45]), 32, 17)
        reject, _ = reasons(got)
        self.assertTrue(reject['time_truncation'][0])
        self.assertTrue(reject['range_truncation'][1])
        self.assertTrue(reject['parent_safe_mask'][2])
        self.assertTrue(reject['accepted'][3])

    def test_observed_but_nonfinite_zero_row_and_good(self):
        raw = np.ones((128, 80), dtype=np.complex64)
        raw[20, 25] = np.nan
        raw[72, :] = 0
        got = crop_stage(raw, Geometry(), np.array([22, 66, 100]), np.array([25, 45, 35]), 32, 17)
        reject, structural = reasons(got)
        self.assertTrue(reject['nonfinite_complex_samples'][0])
        self.assertTrue(reject['zero_row_or_column'][1])
        self.assertTrue(structural['zero_row_in_every_finite_crop'][1])
        self.assertTrue(reject['accepted'][2])


if __name__ == '__main__':
    unittest.main()
