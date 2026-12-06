"""Check paired eligibility and fixed direction counts without external reads."""

import unittest

import numpy as np

from study import ARMS, choose, paired, table


class PairedPowerTests(unittest.TestCase):
    def test_same_relative_support_in_high_order_union(self):
        field = np.full((4, 3, 2, 2, 169), np.nan)
        field[0, 1, :, 0, :16] = np.array([[45.], [25.]])
        field[0, 2, :, 1, :16] = np.array([[25.], [40.]])
        field[1, 0, :, 1, :16] = np.array([[28.], [32.]])
        field[2, 1, 0, 0, :16] = 45
        field[2, 1, 1, 1, :16] = 42
        field[3, 1, :, 0, :16] = 48
        center = np.array([30., 21., 20., np.nan])
        eligible, delta = paired(center, field)
        np.testing.assert_array_equal(eligible.any(axis=(1, 2)), [True, True, False, False])

        roles = np.array(['explicit_nonship', 'tp', 'explicit_nonship', 'tp'])
        facility = np.array([True, False, False, True])
        ready, peak = choose(eligible, delta, ARMS['high'])
        np.testing.assert_array_equal(ready, [True, False, False, False])
        np.testing.assert_array_equal(peak[0], [15., 10.])
        diagnostic = table(roles, facility, ready, peak)
        self.assertEqual(diagnostic['all']['explicit_nonship']['both_hit'], 1)
        self.assertEqual(diagnostic['inside_facility_50m']['explicit_nonship']['true_above_by_3db'], 1)
        self.assertEqual(diagnostic['outside_facility_50m']['explicit_nonship']['paired'], 0)

        ready, peak = choose(eligible, delta, ARMS['first'])
        diagnostic = table(roles, facility, ready, peak)
        self.assertEqual(diagnostic['outside_facility_50m']['tp']['rotation_only'], 1)


if __name__ == '__main__':
    unittest.main()
