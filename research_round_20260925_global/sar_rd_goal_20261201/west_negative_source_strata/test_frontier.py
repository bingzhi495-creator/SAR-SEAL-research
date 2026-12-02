"""Small independent exhaustive threshold checks with ties and reference overlap."""

from itertools import product
import random
import unittest

from audit import evaluate_groups


def direct_options(rows, grants):
    cutoffs = [float("inf"), *{x[0] for x in rows}]
    output = []
    for cutoff in cutoffs:
        cost = 0
        possible = 0
        for score, forced, linked in rows:
            if score >= cutoff:
                cost += forced
                possible |= linked & ~grants
        output.append((cost, possible))
    return output


class FrontierTests(unittest.TestCase):
    def test_exhaustive_with_tied_groups_and_grants(self):
        rng = random.Random(20261201)
        for _ in range(120):
            groups = {
                g: [(rng.randint(0, 4), bool(rng.randrange(2)), 0 if rng.randrange(3) == 0 else rng.randrange(128))
                    for i in range(rng.randrange(1, 7))]
                for g in range(rng.randrange(1, 6))
            }
            grants = rng.randrange(128)
            target, ceiling = rng.randrange(8), 3
            highest = [grants.bit_count()] * (ceiling + 1)
            least = None
            for scenario in product(*(direct_options(rows, grants) for rows in groups.values())):
                cost = sum(parts[0] for parts in scenario)
                total_upper = grants.bit_count() + sum(parts[1].bit_count() for parts in scenario)
                if total_upper >= target and (least is None or cost < least):
                    least = cost
                if cost <= ceiling:
                    possible = grants
                    for _, mask in scenario:
                        possible |= mask
                    for budget in range(cost, ceiling + 1):
                        highest[budget] = max(highest[budget], possible.bit_count())
            actual = evaluate_groups(groups, grants, ceiling, target)
            self.assertEqual(actual["ships_upper_bound_by_budget"], highest)
            self.assertEqual(actual["target_extra_lower_bound"], least)

    def test_distinct_ships_ignore_one_to_one_is_intentional(self):
        groups = {
            ("early", "coast"): [(4, True, 0), (4, False, 1 | 2), (2, False, 4)],
            ("late", "open"): [(5, False, 2 | 8), (3, True, 0)]
        }
        actual = evaluate_groups(groups, 16, 3, 5)
        self.assertEqual(actual["ships_upper_bound_by_budget"], [3, 5, 5, 5])
        self.assertEqual(actual["target_extra_lower_bound"], 1)
        self.assertEqual(actual["cross_group_possible_ship_incidences_in_excess_of_unique"], 1)


if __name__ == "__main__":
    unittest.main()