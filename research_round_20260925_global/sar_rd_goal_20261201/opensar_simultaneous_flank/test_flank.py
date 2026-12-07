import unittest

import numpy as np
import torch

from flank import FlankModel, channels_from_power, contrasts


class FlankTests(unittest.TestCase):
    def test_maximum_background_matches_minimum_contrast(self):
        target = np.array([10.0, 7.0])
        left = np.array([1.0, 4.0])
        right = np.array([3.0, 2.0])
        a = contrasts(target, np.maximum(left, right), 1e-12)
        np.testing.assert_allclose(a, np.minimum(contrasts(target, left, 1e-12),
                                                contrasts(target, right, 1e-12)))

    def test_three_controls_are_invariant_to_swapping_range_sides(self):
        x = np.random.default_rng(80).uniform(.1,10,size=(64,33))
        a, flipped = channels_from_power(x), channels_from_power(x[:,::-1])
        for name in a:
            np.testing.assert_allclose(a[name], flipped[name], rtol=1e-7, atol=1e-7)
            np.testing.assert_allclose(a[name], channels_from_power(3.4*x)[name], rtol=1e-7, atol=1e-7)

    def test_control_keeps_fixed_input_and_has_zero_initial_residual(self):
        rng = np.random.default_rng(84)
        maps = channels_from_power(rng.lognormal(size=(64,33)))
        for channel in maps.values():
            np.testing.assert_array_equal(channel[0],maps["same_max"][0])
        model = FlankModel()
        x = torch.randn(4,8,64)
        h = torch.randn(4,9)
        add = torch.randn(4,2,64)
        torch.testing.assert_close(model(x,h,add),model.old(x,h))


if __name__ == "__main__":
    unittest.main()
