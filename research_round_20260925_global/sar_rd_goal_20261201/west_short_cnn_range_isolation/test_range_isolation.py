import unittest

import numpy as np
import torch

from range_isolation import RangeIsolation, placebo_target, split_bands


class RangeIsolationTest(unittest.TestCase):
    def test_isolated_regions_keep_native_support_and_swapped_guard(self):
        x = torch.arange(17).repeat(2, 1, 64, 1).float()
        bands = split_bands(x)
        self.assertEqual(bands[0, :, 0, 0].tolist(),
                         [[0, 1, 2, 3, 4], [6, 7, 8, 9, 10], [12, 13, 14, 15, 16]])
        model = RangeIsolation().eval()
        shifted = x.clone()
        shifted[..., [5, 11]] = 10000
        with torch.inference_mode():
            torch.testing.assert_close(model(split_bands(x), torch.tensor([1, 0])),
                                       model(split_bands(shifted), torch.tensor([1, 0])))
        p = np.array([[5, 10], [10, 5], [1, 1], [0, 0], [2, 3], [3, 2]])
        self.assertEqual(set(placebo_target(p).tolist()), {0, 2})
        np.testing.assert_array_equal(placebo_target(p[::-1]), placebo_target(p).numpy()[::-1])


if __name__ == "__main__":
    unittest.main()
