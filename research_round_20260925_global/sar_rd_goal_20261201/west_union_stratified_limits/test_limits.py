import unittest
from types import SimpleNamespace

import numpy as np

from limits import Frame, policy_limits


class UnionPolicyTests(unittest.TestCase):
    def test_ambiguous_references_and_lower_rescue(self):
        calls = np.array(((4, 0, 0), (4, 0, 1), (4, 0, 2), (3, 0, 3), (3, 0, 4)))
        graph = SimpleNamespace(events=(["ship", None], ["ship", None]),
                                order={tuple(row[1:]): i for i, row in enumerate(calls)},
                                neighbors=[([0, 1], "unmatched"), ([], "explicit_nonship"),
                                           ([0], "unmatched"), ([1], "unmatched"),
                                           ([], "unmatched")])
        # Row 1 blocks keeping the entire short-only group under zero budget.
        frame = Frame(graph, calls, calls[:, 0] >= 4, np.array([1, 2, 2, 1, 0]))
        result = policy_limits([frame], handled=(1,), kept=(), target=2)
        self.assertEqual(result, dict(known_nonships=0, high_capacity=1, available_capacity=2,
                                      min_existing_lower_promotions=1))
        immediate = policy_limits([frame], handled=(1,), kept=(2,), target=2)
        self.assertEqual(immediate, dict(known_nonships=1, high_capacity=2, available_capacity=2,
                                         min_existing_lower_promotions=0))
        unreachable = policy_limits([frame], handled=(), kept=(1,), target=2)
        self.assertIsNone(unreachable["min_existing_lower_promotions"])


if __name__ == "__main__":
    unittest.main()
