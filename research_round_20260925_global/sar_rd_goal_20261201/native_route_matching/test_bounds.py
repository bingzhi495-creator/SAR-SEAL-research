import unittest

from bounds import constrained_size, matching_size


class BoundsTests(unittest.TestCase):
    def test_assignment_can_reroute_to_resolve_a_collision(self):
        self.assertEqual(matching_size([[0, 1], [0]], 2), 2)
        self.assertEqual(matching_size([[0], [0]], 2), 1)
        self.assertEqual(matching_size([[], []], 3), 0)

    def test_one_anchor_and_one_peak_constraints_are_both_enforced(self):
        self.assertEqual(constrained_size([[0, 1]], [[0], [1]], 2), 1)
        self.assertEqual(constrained_size([[0], [0]], [[0, 1]], 2), 1)
        self.assertEqual(constrained_size([[0, 1], [0]], [[0], [1]], 2), 2)
        self.assertEqual(constrained_size([[], []], [[], [0]], 2), 0)


if __name__ == "__main__":
    unittest.main()

