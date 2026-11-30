import unittest

import numpy as np

from rd_pilot import transform, window_bounds


class PhaseHistoryCheck(unittest.TestCase):
    def test_columns_retain_independent_signed_azimuth_frequencies(self):
        rows = np.arange(64)[:, None]
        spectrum, axis, checks = transform(np.exp(2j * np.pi * rows * np.array([6, -11]) / 64), "rectangular")
        np.testing.assert_allclose(axis[np.argmax(abs(spectrum), axis=0)], [6 / 64, -11 / 64], atol=1e-14)
        self.assertLess(checks["fft_roundtrip_relative_l2"], 1e-13)
        self.assertLess(checks["parseval_relative_l2"], 1e-13)

    def test_train395_window_controls_do_not_overlap_or_change_shape(self):
        bounds = window_bounds((357, 163, 585, 209), (691, 512))
        self.assertEqual(bounds["author"], (357, 586, 163, 210))
        self.assertEqual(bounds["same_range_previous_time"], (128, 357, 163, 210))
        self.assertEqual(bounds["same_time_left_range"], (357, 586, 116, 163))
        self.assertEqual(bounds["same_time_right_range"], (357, 586, 210, 257))
        self.assertNotIn("same_range_next_time", bounds)


if __name__ == "__main__":
    unittest.main()
