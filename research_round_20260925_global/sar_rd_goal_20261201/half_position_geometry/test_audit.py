import unittest

import numpy as np

from audit import half_powers, position_metrics, cardinal_losses


class FixedPointTest(unittest.TestCase):
    def test_exact_stationary_match_is_invariant_between_halves(self):
        rng = np.random.default_rng(76)
        t = np.broadcast_to(rng.uniform(-5, 5, (5, 1)), (5, 256))
        shifted = t + np.linspace(-1.0, 1.0, 5)[:, None]
        phase = rng.random((5, 256))
        out = half_powers(shifted, t[2:3], phase - phase[2:3], 1.)
        self.assertGreater(np.min(out[2]), .2)
        np.testing.assert_allclose(out[2], out[2, 0], atol=1e-14)

    def test_relocation_and_direction_comparison(self):
        from audit import SEARCH
        b = np.zeros((25, 2))
        center = np.flatnonzero((SEARCH == [0, 0]).all(1))[0]
        east = np.flatnonzero((SEARCH == [20, 0]).all(1))[0]
        north = np.flatnonzero((SEARCH == [0, 20]).all(1))[0]
        b[center] = [.8, .6]
        b[east] = [.4, .8]
        b[north] = [.7, .2]
        m = position_metrics(b, [0, 0])
        self.assertEqual(m[0], 20.)
        self.assertEqual(m[1], 0.)
        self.assertEqual(m[2], 20.)
        losses = cardinal_losses(b, np.eye(2))
        self.assertEqual(len(losses[0]), 4)
        self.assertEqual(len(losses[1]), 4)


if __name__ == "__main__":
    unittest.main()
