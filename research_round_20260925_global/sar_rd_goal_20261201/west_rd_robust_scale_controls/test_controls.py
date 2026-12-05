from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from study import supply_support_control


class SupportControlTest(TestCase):
    def test_preserves_existing_axes_and_identical_waveform_support(self):
        original = np.array([[.4, .2, .03, .23, -.05, .15],
                             [1.1, .3, np.nan, np.nan, np.nan, np.nan]])
        frame = SimpleNamespace(features={"actual_range_mode": original.copy()},
                                groups={"actual_range_mode": np.array([9, 1])})
        supply_support_control(frame)
        added = frame.features["short_support_only"]
        np.testing.assert_array_equal(original, frame.features["actual_range_mode"])
        np.testing.assert_array_equal(added[:, :4], original[:, :4])
        np.testing.assert_array_equal(np.isfinite(added), np.isfinite(original))
        np.testing.assert_array_equal(added[0, 4:], [0., .2])
        np.testing.assert_array_equal(frame.groups["short_support_only"], [9, 1])
