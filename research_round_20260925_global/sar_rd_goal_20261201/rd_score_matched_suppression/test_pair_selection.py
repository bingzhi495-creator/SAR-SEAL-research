"""Check that pairing controls preserve events and never raise detector scores."""

import unittest

import numpy as np
import torch

from model import matched_pairs, penalty


class SelectionCheck(unittest.TestCase):
    def test_matching_is_within_date_and_keeps_an_equal_multiset(self):
        score = np.array([.0, .25, .40, .65, .68, 1.04, 1.10, 1.14, 1.15, 1.20])
        role = np.array([1, 1, 1, 0, 0, 1, 1, 1, 0, 0])
        day = np.array(["a"] * 5 + ["b"] * 5)
        pairs, control = matched_pairs(score, role, day, k=2)
        np.testing.assert_array_equal(pairs, [[3, 2], [3, 1], [4, 2], [4, 1],
                                              [8, 7], [8, 6], [9, 7], [9, 6]])
        np.testing.assert_array_equal(pairs[:, 0], control[:, 0])
        for d in ("a", "b"):
            scope = day[pairs[:, 0]] == d
            np.testing.assert_array_equal(np.sort(pairs[scope, 1]), np.sort(control[scope, 1]))
            self.assertTrue(np.all(day[control[scope, 1]] == d))

    def test_penalty_is_nonnegative_and_bounded(self):
        raw = torch.tensor([-120., -8., 0., 8., 120.], requires_grad=True)
        delta = penalty(raw)
        self.assertTrue(torch.all((0 <= delta) & (delta <= 2.5)))
        original = torch.tensor([0., -5., 1., 3., 10.])
        self.assertTrue(torch.all(original - delta <= original))
        self.assertTrue(torch.isfinite(torch.autograd.grad(delta.sum(), raw)[0]).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
