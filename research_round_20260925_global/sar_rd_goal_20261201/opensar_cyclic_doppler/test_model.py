import unittest

import numpy as np
import torch

from model import SpectrumHead, encode, shift_waveform


class PeriodicDopplerTests(unittest.TestCase):
    def test_joint_representation_is_invariant_to_integer_shared_doppler_shift(self):
        rng = np.random.default_rng(571)
        wave = rng.normal(size=(128, 33)) + 1j * rng.normal(size=(128, 33))
        maps, hand = encode(wave)
        torch.manual_seed(271)
        model = SpectrumHead(periodic=True).eval()
        base = model(torch.tensor(maps[None]), torch.zeros((1, 9))).item()
        for steps in (8, 16, 24, 32):
            actual, companions = encode(shift_waveform(wave, steps))
            np.testing.assert_allclose(actual, np.roll(maps, steps, axis=-1), atol=2e-6)
            np.testing.assert_allclose(companions["zero"], hand["zero"], atol=2e-7)
            score = model(torch.tensor(actual[None]), torch.zeros((1, 9))).item()
            self.assertAlmostEqual(score, base, places=6)

    def test_padding_arms_share_parameters_and_input_slots(self):
        shapes = []
        for periodic in (False, True):
            torch.manual_seed(271)
            head = SpectrumHead(periodic=periodic)
            shapes.append([parameter.detach().numpy() for parameter in head.parameters()])
        for first, second in zip(*shapes):
            np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
