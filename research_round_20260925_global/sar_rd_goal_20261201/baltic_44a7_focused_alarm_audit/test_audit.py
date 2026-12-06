import unittest

import numpy as np

from study import read_features, set_scope


class TestFocusedAudit(unittest.TestCase):
    def test_constant_and_a_central_double_pol_target(self):
        values = np.zeros((33, 33, 2))
        center, guard = set_scope()
        self.assertEqual(read_features(values, center, guard), (0., 0.))
        values[16, 16] = [12, 9]
        self.assertEqual(read_features(values, center, guard), (9., 9.))
        values[16, 16, 1] = np.nan
        self.assertIsNone(read_features(values, center, guard))

    def test_control_window_uses_actual_dual_pol_coverage(self):
        values = np.zeros((33, 33, 2))
        center, guard = set_scope()
        values[:, :, 1][guard] = np.nan
        self.assertIsNone(read_features(values, center, guard))


if __name__ == "__main__":
    unittest.main()
