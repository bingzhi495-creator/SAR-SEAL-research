"""Check complete score ties and the difference between shared and separate cuts."""

import unittest

import numpy as np

from audit import policy_prefix, potential


class BoundTests(unittest.TestCase):
    def test_complete_ties(self):
        rows = [(0.9, 1, False, False), (0.9, 0, True, True), (0.8, 2, False, False)]
        got = policy_prefix(rows, 0)
        np.testing.assert_array_equal(got, [[0,0,0],[1,1,1],[2,1,1]])

    def test_separate_thresholds_relax_cost_without_changing_granted_ship(self):
        first = (
            np.array([[1.0], [0.9], [0.8]]),
            np.array([[0.,0.,0.],[1600.,0.,0.],[600.,0.,0.]]),
            [("ship", [0.,0.,0.]),("ship",[600.,0.,0.])],
            ["tp","unmatched","tp"], [1,0,0],
        )
        other = (
            np.array([[0.3]]),
            np.array([[0.,0.,0.]]),
            [("ship",[0.,0.,0.])],
            ["tp"], [0],
        )
        got = potential([first,other],3,0)
        self.assertEqual(got["free_ships_near_any_earlier_record"],1)
        self.assertEqual(got["cumulative"]["common_score"]["all_unavoidable"]["max_ships_at_area_budget"],1)
        self.assertEqual(got["cumulative"]["each_date_score"]["all_unavoidable"]["max_ships_at_area_budget"],2)
        self.assertEqual(got["cumulative"]["each_date_score"]["all_unavoidable"]["minimum_extras_at_target"],1)
        self.assertEqual(got["cumulative"]["each_date_score"]["explicit_only"]["max_ships_at_area_budget"],3)


if __name__ == "__main__":
    unittest.main()
