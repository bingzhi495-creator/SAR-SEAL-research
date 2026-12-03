"""Confirm transfer geometry reaches exactly the published candidate windows."""

import unittest
from types import SimpleNamespace

import numpy as np

from transfer import capture_guard, score_windows


class TransferControls(unittest.TestCase):
    def test_static_and_zero_steering_equal_exact_public_window(self):
        class Geometry:
            def valid(self, time, native):
                return (time >= 0) & (time < 128) & (native >= 0) & (native < 96)

        def stationary(params, time, row, col):
            track = np.broadcast_arrays(time, col)[1]
            return track, np.zeros_like(track), np.zeros_like(track)

        radar = SimpleNamespace(phase_coordinates=stationary)
        rng = np.random.default_rng(444)
        raw = (rng.normal(size=(128, 96)) + 1j * rng.normal(size=(128, 96))).astype("c8")
        coords = np.asarray([(64, 10, 32), (63, 10, 32)])
        expected = score_windows(raw[None, :, 16:49])[0]
        first = capture_guard(raw, (Geometry(),), coords, radar, steered=False)
        second = capture_guard(raw, (Geometry(),), coords, radar, steered=True)

        np.testing.assert_array_equal(first[0], expected)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertTrue(np.isnan(first[1]).all())
        self.assertTrue(np.isnan(second[1]).all())


if __name__ == "__main__":
    unittest.main()
