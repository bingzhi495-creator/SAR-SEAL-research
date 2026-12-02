"""Independent hand checks for wrapped RD lookup and holdout selection."""
import unittest
import numpy as np

from measure import select_branches, spectrum_at, supported_scores


class MotionSearchTest(unittest.TestCase):
    def test_exact_and_wrapped_bilinear_samples(self):
        power = np.arange(12).reshape(3, 4)
        frequency = np.array([-10., 0., 10.])
        delay = np.arange(4.)
        x = spectrum_at(power, np.array([-10., 20., 15., 10.]),
                        np.array([.5, 1., 1.5, -1.]), frequency, delay)
        np.testing.assert_allclose(x[:3], [.5, 1., 5.5])
        self.assertTrue(np.isnan(x[3]))

    def test_final_window_cannot_change_choice(self):
        s = np.zeros((3, 17, 1, 1))
        s[:2, 2, 0, 0] = [7., 6.]
        s[2, 2, 0, 0] = 5.
        s[2, 6, 0, 0] = 3.
        s[2, 4, 0, 0] = 999.
        arm, chosen = select_branches(s)
        self.assertEqual(chosen.item(), 2)
        self.assertEqual(arm["velocity_confirm"].item(), 5.)
        self.assertEqual(arm["reverse_confirm"].item(), 3.)
        self.assertEqual(arm["unconfirmed_search"].item(), 6.)


    def test_partial_support_respects_reversed_control_and_static(self):
        grid = np.ones((3, 17, 3, 3))
        valid = grid.astype(bool)
        valid[2, 1, 1, 1] = False
        valid[0, 2, 1, 1] = False
        ring = lambda x: 100 * x
        score = lambda field, water, core, count: np.where(core, field, -np.inf)
        stable, stable_core, available = supported_scores(grid, valid, np.ones((3, 3), bool),
                                                           ring, score, True)
        self.assertTrue(stable_core[1, 1])
        self.assertTrue(np.isfinite(stable[:, 0, 1, 1]).all())
        self.assertEqual(available[[1, 2, 5, 6], 1, 1].sum(), 0)
        self.assertTrue(available[3, 1, 1])
        self.assertFalse(supported_scores(grid, valid, np.ones((3, 3), bool), ring, score, False)[1][1, 1])


if __name__ == "__main__":
    unittest.main()
