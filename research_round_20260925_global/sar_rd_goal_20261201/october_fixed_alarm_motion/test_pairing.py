"""Regression tests for fixed identities and cardinality before distance."""
import unittest

import numpy as np

from audit import pair_tracks, edge_masks


class FixedPairingTest(unittest.TestCase):
    def test_two_contacts_cannot_take_other_vessels_alarm_twice(self):
        alarms = np.array([[1, 0., 0.], [1, 100., 0.], [2, 10., 0.]])
        references = {"wide": {1: np.array([40., 0.]), 2: np.array([100., 0.])},
                      "narrow": {1: np.array([0., 0.])}}
        paired = pair_tracks(alarms, references, 65.)
        self.assertEqual(paired, {"wide": 1, "narrow": 0})
        masks = edge_masks(alarms, {"wide": {2: np.array([0., 0.])}}, 20.)
        np.testing.assert_array_equal(masks["wide"], [False, False, True])

    def test_evaluation_keeps_apparent_partner_and_same_burst(self):
        alarms = np.array([[1, 0., 0.], [1, 500., 0.], [2, 0., 0.]])
        apparent = {"known": {1: np.array([480., 0.])}}
        ground = {"known": {1: np.array([20., 0.]), 2: np.array([500., 0.])}}
        paired = pair_tracks(alarms, apparent, 120.)
        masks = edge_masks(alarms, ground, 120.)
        self.assertEqual(paired, {"known": 1})
        self.assertFalse(masks["known"][paired["known"]])
        self.assertEqual(pair_tracks(alarms, ground, 120.), {"known": 0})


if __name__ == "__main__":
    unittest.main()
