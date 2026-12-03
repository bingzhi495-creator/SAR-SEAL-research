import unittest

from prefix_capacity import prefix_curve, optimal_allocation


class PrefixCapacityTests(unittest.TestCase):
    def test_augmenting_path_reassigns_a_previously_seen_candidate(self):
        graph = [(0,1), (0,), (), (1,), (2,)]
        self.assertEqual(prefix_curve(graph), [0,1,2,2,2,3])

    def test_reference_counts_are_allocated_across_independent_dates(self):
        first, second = [0,0,1,2], [0,1,1,1,2]
        self.assertEqual(optimal_allocation(first,second,2), (3,2,1,1))
        self.assertIsNone(optimal_allocation(first,second,5))
