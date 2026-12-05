"""Check that the shared description keeps only the common spatial axis."""

import unittest

import torch

from feature import range_description


class RangeDescriptionTest(unittest.TestCase):
    def test_azimuth_order_invariant_but_range_order_retained(self):
        x = torch.arange(1., 49.).reshape(2, 1, 3, 8)
        encoded = range_description(x)
        torch.testing.assert_close(encoded, range_description(x.flip(2)))
        torch.testing.assert_close(encoded.norm(dim=1), torch.ones(2))
        self.assertFalse(torch.allclose(encoded, range_description(x.flip(3))))


if __name__ == "__main__":
    unittest.main()
