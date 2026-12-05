"""Small exact matching cases for the shared false-alert integer program."""

import unittest

from scipy.sparse import csr_matrix

from budget import minimum_cost


class BudgetTest(unittest.TestCase):
    def test_same_charged_alarm_is_paid_once_across_distinct_ships(self):
        graph = csr_matrix([[1, 0], [0, 1], [0, 1]])
        receipt = minimum_cost([{11}, {11}, {19, 23}], graph, target=2, limit=3)
        self.assertEqual(receipt["certified_minimum"], 1)
        self.assertEqual(receipt["verified_matched"], 2)

    def test_two_candidates_for_same_ship_cannot_reach_two(self):
        graph = csr_matrix([[1], [1]])
        receipt = minimum_cost([set(), set()], graph, target=2, limit=3)
        self.assertIsNone(receipt["certified_minimum"])
        self.assertEqual(receipt["lower_bound"], 4)

    def test_disjoint_forced_alerts_cannot_share_one_unit(self):
        graph = csr_matrix([[1, 0], [0, 1]])
        receipt = minimum_cost([{30}, {31}], graph, target=2, limit=1)
        self.assertIsNone(receipt["certified_minimum"])
        self.assertEqual(receipt["lower_bound"], 2)


if __name__ == "__main__":
    unittest.main()
