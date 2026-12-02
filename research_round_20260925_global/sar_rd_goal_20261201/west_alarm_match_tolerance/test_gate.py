"""Small exact checks for association uncertainty and group decisions."""
import unittest

import numpy as np

from gate_audit import Site, allowed, bottleneck, capacity, required_groups


class GateTest(unittest.TestCase):
    def test_short_radius_does_not_erase_nominal_reference_ambiguity(self):
        x = Site("a", np.zeros(3), ((0, "ship", 80.), (1, "nonship", 180.)), "explicit_nonship")
        self.assertEqual(allowed(x, 120., False), (0,))
        self.assertEqual(allowed(x, 120., True), ())

    def test_exact_radius_witness_requires_distinct_ship(self):
        x = Site("a", np.zeros(3), ((0, "ship", 95.), (1, "ship", 155.)), "unmatched")
        y = Site("a", np.array([40., 0., 0.]), ((0, "ship", 100.),), "unmatched")
        self.assertEqual(bottleneck([[x, y]], 2, False), 155.)
        self.assertIsNone(bottleneck([[x, y]], 2, True))
        self.assertEqual(capacity([x, y], 160., True, False)["ships"], 1)

    def test_minimum_corroborated_groups_uses_largest_exact_gains(self):
        self.assertEqual(required_groups([0, 2, 1, 4], 5), 2)
        self.assertIsNone(required_groups([0, 2, 1], 4))


if __name__ == "__main__":
    unittest.main()
