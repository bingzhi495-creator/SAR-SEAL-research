import unittest
import numpy as np

from transport_rank import assign_original_values, apply_to_subset


class TransportRankTest(unittest.TestCase):
    def test_reassigns_slots_with_same_tail_count_and_fixed_unmeasured(self):
        original = np.array([1., 2., 2., 4., 5., 6.])
        wanted = np.array([8., 3., 7., 10., 1., 2.])
        groups = np.array([[0, 0], [0, 0], [0, 0], [0, 0], [1, 0], [1, 0]])
        valid = np.array([True, True, False, True, True, True])
        mapped = assign_original_values(original, wanted, valid, groups)
        np.testing.assert_array_equal(mapped, [2., 1., 2., 4., 5., 6.])
        for cut in original:
            for group in (0, 1):
                chosen = groups[:, 0] == group
                self.assertEqual((original[chosen] >= cut).sum(), (mapped[chosen] >= cut).sum())

    def test_subset_reuses_shared_assignment_and_preserves_new_positions(self):
        full = np.array([[1., 0., 3.], [2., 2., 4.]])
        sub = np.array([[2., 2., 4.], [3., 5., 5.], [1., 0., 3.]])
        out, shared = apply_to_subset(full, sub, np.array([2., 1.]))
        np.testing.assert_array_equal(out, [1., 3., 2.])
        self.assertEqual(shared, 2)


if __name__ == "__main__":
    unittest.main()
