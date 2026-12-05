import unittest

import numpy as np

import study


class AllPoolRerankTest(unittest.TestCase):
    def test_equal_inputs_and_range(self):
        calls = np.array([[0., 1, 2], [.3, 3, 4], [-3., 5, 6]])
        raw = np.arange(24., dtype=float).reshape(3, 8)
        raw[2] = np.nan
        valid = np.isfinite(raw).all(axis=1)
        design = study.designs(calls[valid], raw[valid], -.2,
                               np.zeros(3), np.ones(3))
        for value in design.values():
            self.assertEqual(value.shape, (2, 3))
            np.testing.assert_array_equal(value[:, :2], design["whole"][:, :2])
        np.testing.assert_array_equal(design["whole"][:, 2], 0.)
        for name, column in (("wrong", 7), ("aligned", 6)):
            np.testing.assert_allclose(design[name][:, 2], np.tanh(raw[valid, column]))
        for width in (0., .5, 1.):
            changed = study.updated(calls, np.array([-.5, .25, 0.]), width)
            np.testing.assert_allclose(changed[:, 0], calls[:, 0] + width*np.array([-.5, .25, 0.]))
            np.testing.assert_array_equal(changed[:, 1:], calls[:, 1:])
            np.testing.assert_array_equal(changed[~valid], calls[~valid])

    def test_global_threshold_needs_both_days_and_preserves_ties(self):
        values = {
            "one": [(1., "tp"), (.6, "tp"), (.3, "unmatched")],
            "two": [(.8, "explicit_nonship"), (.6, "tp"), (.6, "duplicate"), (.5, "tp")],
        }
        cuts = study.calibration_cuts(values, {"one": 2, "two": 1}, 4, 1230.)
        self.assertEqual(cuts, {"high": .5, "strict": 1.})
        low_rate = study.calibration_cuts(values, {"one": 2, "two": 2}, 4, 0.)
        self.assertEqual(low_rate["high"], .5)


if __name__ == "__main__":
    unittest.main()
