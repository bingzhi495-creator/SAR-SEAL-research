"""Analytic and exhaustive checks for alternate rescues."""
from itertools import product
from random import Random
import unittest

from alternate_audit import RescueGroup, choices, optimize


class RescueTest(unittest.TestCase):
    def test_replacing_an_existing_ship_can_remove_a_whole_conflicted_group(self):
        groups = [RescueGroup(2, 2, 1, 3), RescueGroup(1, 0, 1, 0)]
        result = optimize(groups, 3, 0)
        self.assertEqual(result["geometry_deficit"], 0)
        self.assertEqual(result["min_new_if_whole_groups_only"], 2)
        self.assertEqual(result["min_old_groups_to_split_at_geometric_minimum"], 1)

    def test_new_matched_site_can_restore_recall_with_one_resolution(self):
        groups = [RescueGroup(2, 0, 0, 0), RescueGroup(0, 1, 1, 0)]
        result = optimize(groups, 3, 0)
        self.assertEqual(result["geometry_deficit"], 1)
        self.assertEqual(result["min_new_if_whole_groups_only"], 1)
        self.assertEqual(result["min_old_groups_to_split_at_geometric_minimum"], 0)

    def test_minimum_new_candidates_and_group_splits_agree_with_enumeration(self):
        rng = Random(20261203)
        for _ in range(60):
            groups = [RescueGroup(base, old_replaced + novel, novel, rng.randrange(3))
                      for base, old_replaced, novel in ((b, rng.randrange(b + 1), rng.randrange(3))
                                                      for b in (rng.randrange(3) for _ in range(4)))]
            target, budget = rng.randrange(1, 7), rng.randrange(4)
            deficit = max(0, target - sum(g.baseline for g in groups))
            feasible = []
            for items in product(*(choices(g, True) for g in groups)):
                ships, extras, new, repairs = (sum(column) for column in zip(*items, strict=True))
                if ships >= target and extras <= budget:
                    feasible.append((new, repairs))
            actual = optimize(groups, target, budget)
            self.assertEqual(actual["min_new_if_whole_groups_only"],
                             min((new for new, repairs in feasible if not repairs), default=None))
            self.assertEqual(actual["min_old_groups_to_split_at_geometric_minimum"],
                             min((repairs for new, repairs in feasible if new <= deficit), default=None))


if __name__ == "__main__":
    unittest.main()
