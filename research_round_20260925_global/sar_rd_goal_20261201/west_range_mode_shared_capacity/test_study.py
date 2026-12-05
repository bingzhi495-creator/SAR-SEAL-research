from unittest import TestCase

import numpy as np

from study import readout_columns


class SharedSupportTests(TestCase):
    def test_retains_missing_waveforms_without_promoting_them(self):
        penalty = np.array([.4, 0., .9])
        parent = np.array([1.2, -.1, .7])
        support = np.array([True, False, True])
        columns = readout_columns(parent, support, {"hann": penalty, "phase": penalty})
        np.testing.assert_allclose(columns[:, 0], [0., np.nan, 0.], equal_nan=True)
        np.testing.assert_allclose(columns[:, 1], parent)
        np.testing.assert_allclose(columns[:, 2], [-.2, np.nan, -.45], equal_nan=True)
        np.testing.assert_allclose(columns[:, 3], [1., np.nan, .25], equal_nan=True)
        np.testing.assert_equal(columns[:, 2:4], columns[:, 4:6])

    def test_rejects_an_arm_with_different_measured_support(self):
        with self.assertRaisesRegex(ValueError, "same native support"):
            readout_columns(np.array([1.2, -.1]), np.array([True, False]),
                            {"hann": np.array([.4, .8])})
