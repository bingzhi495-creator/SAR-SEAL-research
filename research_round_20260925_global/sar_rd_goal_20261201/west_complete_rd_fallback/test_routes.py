"""Exercise complete routing and ensure absent RD cells do not affect a score."""

import unittest
import numpy as np

from bridge import dense_features, routes


class TestCoveredRouting(unittest.TestCase):
    def test_dense_uses_only_observed_power(self):
        p = np.arange(50, dtype=float).reshape(1, 2, 5, 5)
        mask = np.ones((1, 5, 5), dtype=bool)
        mask[:, 1, 1] = False
        changed = p.copy()
        changed[:, :, 1, 1] = 1.e30
        output = dense_features(p, mask)
        np.testing.assert_array_equal(dense_features(changed, mask), output)
        np.testing.assert_allclose(output[0, 2:], [1, 1], atol=1.e-12)

    def test_native_or_measured_ground_input_covers_all_rows(self):
        base = np.array([4., 5., 6.])
        dense, native, old, wrong, scalar = [base-d for d in (1, 2, 3, 4, 5)]
        support = np.array([True, True, False])
        nine = np.array([True, False, False])
        out = routes(base, dense, native, old, wrong, scalar, support, nine)
        np.testing.assert_array_equal(out["single_no_fallback"], [2., 3., 6.])
        np.testing.assert_array_equal(out["single_plus_dense"], [2., 3., 5.])
        np.testing.assert_array_equal(out["three_stage"], [1., 3., 5.])
        np.testing.assert_array_equal(out["three_stage_wrong"], [1., 1., 5.])
        np.testing.assert_array_equal(out["three_stage_scalar"], [1., 0., 5.])


if __name__ == "__main__":
    unittest.main()

