"""Check that operational quota selection preserves fallbacks and exact rank boundaries."""

import unittest

import numpy as np

from selection import select


class TrafficPrefixTest(unittest.TestCase):
    def test_full_budget_can_exchange_low_and_high_base_candidates(self):
        base = np.array([1.0, 0.1, -0.05, -1.0])
        order = np.array([1.0, -0.1, 0.12, -1.0])
        support = np.array([False, True, True, False])
        kept, receipt = select(base, order, support, cutoff=0.0, percent=100)
        np.testing.assert_array_equal(kept, [0, 2])
        self.assertEqual(receipt, dict(inherited_reports=2, requested_cap=2,
                                       fallback_reports=1, realized_reports=2, floor_excess=0))

    def test_fallback_floor_is_reported_without_dropping_unmeasured_rows(self):
        kept, receipt = select(np.array([0.5, 1.0, 1.3]), np.array([0.5, 1.0, 1.3]),
                               np.array([False, False, True]), cutoff=0.0, percent=50)
        np.testing.assert_array_equal(kept, [0, 1])
        self.assertEqual(receipt["requested_cap"], 1)
        self.assertEqual(receipt["floor_excess"], 1)

    def test_shared_count_between_orders_and_stable_tie_breaking(self):
        base = np.array([-1.0, 0.4, 0.4, 0.8])
        rank = np.zeros(4)
        rows, receipt = select(base, rank, np.ones(4, dtype=bool), cutoff=0.0, percent=100)
        np.testing.assert_array_equal(rows, [1, 2, 3])
        self.assertEqual(receipt["realized_reports"], 3)


if __name__ == "__main__":
    unittest.main()
