"""Public test for the geometry and control of the artificial shift experiment."""

import unittest

import numpy as np
import torch

from profile_distill import HEAD_RADIUS, RangeHead, range_inputs, soft_targets


class ShiftControls(unittest.TestCase):
    def test_static_peak_tracks_known_physical_range_column(self):
        data = np.full((1, 128, 33), -0.75, dtype=np.float32)
        data[:, 58:63, 16] = .75
        feature, baseline = range_inputs(data)
        self.assertEqual(feature.shape, (1, 17, 3, 17))
        np.testing.assert_array_equal(baseline[0], np.arange(16, -1, -1))
        focus = soft_targets(data)
        np.testing.assert_array_equal(np.argmax(focus[0], axis=1), np.arange(16, -1, -1))
        np.testing.assert_allclose(focus[0].sum(axis=1), 1.)

    def test_head_shift_equivariance_away_from_boundary(self):
        torch.manual_seed(7)
        model = RangeHead()
        x = torch.randn(3, 3, 17)
        translated = torch.roll(x, 1, dims=2)
        with torch.no_grad():
            output, shifted = model(x), model(translated)
        torch.testing.assert_close(output[:, HEAD_RADIUS:-HEAD_RADIUS-1],
                                   shifted[:, HEAD_RADIUS+1:-HEAD_RADIUS], atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()

