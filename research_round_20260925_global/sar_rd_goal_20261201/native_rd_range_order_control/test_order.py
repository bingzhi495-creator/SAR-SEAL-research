"""Ensure order controls keep the same object and only vary its teacher description."""
import unittest

import torch

from study import order_controls


class OrderTest(unittest.TestCase):
    def test_controls_preserve_events_and_are_stable_across_slices(self):
        raw = torch.arange(1., 49.).reshape(3, 16)
        x = torch.nn.functional.normalize(raw, dim=1)
        ids = [9, 32, 11]
        permuted, pooled = order_controls(x, ids)
        torch.testing.assert_close(permuted.reshape(3, 4, 4).sort(2).values,
                                   x.reshape(3, 4, 4).sort(2).values)
        self.assertTrue(torch.ne(permuted, x).any(1).all())
        torch.testing.assert_close(order_controls(x[1:], ids[1:])[0], permuted[1:])
        torch.testing.assert_close(pooled.reshape(3, 4, 4).diff(dim=2), torch.zeros(3, 4, 3))
        torch.testing.assert_close(pooled.norm(dim=1), torch.ones(3))


if __name__ == "__main__":
    unittest.main()
