"""Analytic and exhaustive checks for whole-group and split-group capacity."""
from itertools import product
from random import Random
import unittest

import numpy as np

from audit_groups import Alarm, build_groups, frontier


class GroupTest(unittest.TestCase):
    def test_retaining_groups_can_require_one_selective_split(self):
        out = frontier([(2, 2), (1, 0), (2, 5), (0, 10)], target=3, budget=1)
        self.assertEqual(out["max_ships_whole_groups_by_extra"], [1, 1])
        self.assertEqual(out["min_extra_whole_groups_at_target"], 2)
        self.assertEqual(out["min_mixed_groups_to_split_by_extra"], [1, 1])

    def test_shared_ship_is_not_counted_twice_in_a_group(self):
        alarms = [Alarm("a", np.array([x, 0, 0]), neighbors, "unmatched")
                  for x, neighbors in ((0, (0,)), (399, (0,)), (900, (1,)))]
        groups = build_groups(alarms, 400, False)
        self.assertEqual(sorted((r["ships"], r["extra"]) for r in groups), [(1, 0), (1, 1)])

    def test_cross_date_sites_share_territory_without_merging_identities(self):
        alarms = [Alarm(day, np.array([0, 0, 0]), (0,), "unmatched") for day in ("a", "b")]
        self.assertEqual(len(build_groups(alarms, 400, False)), 2)
        group, = build_groups(alarms, 400, True)
        self.assertEqual(group["ships"], 2)

    def test_integer_frontier_agrees_with_enumeration(self):
        rng = Random(20261203)
        for _ in range(120):
            groups = [(rng.randrange(4), rng.randrange(5)) for _ in range(6)]
            target = rng.randrange(1, 12)
            outcomes = []
            for actions in product(range(3), repeat=len(groups)):
                if any(action == 2 and (ships == 0 or extra == 0)
                       for action, (ships, extra) in zip(actions, groups, strict=True)):
                    continue
                ships = sum(n for action, (n, _) in zip(actions, groups, strict=True) if action > 0)
                extra = sum(n for action, (_, n) in zip(actions, groups, strict=True) if action == 1)
                outcomes.append((ships, extra, actions.count(2)))
            whole = [(ships, extra) for ships, extra, changed in outcomes if not changed]
            actual = frontier(groups, target, 3)
            self.assertEqual(actual["max_ships_whole_groups_by_extra"],
                             [max(ships for ships, extra in whole if extra <= cap) for cap in range(4)])
            self.assertEqual(actual["min_extra_whole_groups_at_target"],
                             min((extra for ships, extra in whole if ships >= target), default=None))
            self.assertEqual(actual["min_mixed_groups_to_split_by_extra"],
                             [min((changed for ships, extra, changed in outcomes
                                   if ships >= target and extra <= cap), default=None) for cap in range(4)])


if __name__ == "__main__":
    unittest.main()
