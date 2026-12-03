"""Check geometric direction and score support on deterministic synthetic inputs."""
import unittest

import numpy as np

from replay import C, geometry, local_score


class GridTest(unittest.TestCase):
    def test_geometry_matches_the_two_leg_delay_and_timed_doppler(self):
        t = np.arange(8) * .0002
        tx = np.stack((7500*t, np.zeros_like(t), np.full_like(t, 550000.)), axis=1)
        pvp = {"TxTime": t, "TxPos": tx, "RcvPos": tx, "SRPPos": np.zeros_like(tx)}
        target = np.array([[1500., 1000., 0.]])
        frequency = 9.8e9
        tau = (2 * np.linalg.norm(tx-target, axis=1) - 2 * np.linalg.norm(tx, axis=1)) / C
        fit = np.polyfit(t, tau, 1)
        f, delay, low, high = geometry(target, pvp, frequency, 1)
        np.testing.assert_allclose([f[0],delay[0],low[0],high[0]],
                                   [frequency*fit[0],tau.mean(),tau.min(),tau.max()], rtol=1.e-10)
        np.testing.assert_allclose(geometry(target, pvp, frequency, -1)[0], -f)

    def test_guard_keeps_the_center_out_of_its_own_reference(self):
        rng = np.random.default_rng(99)
        power = np.exp(rng.normal(size=(17,17)))
        mask = np.ones_like(power, dtype=bool)
        low = local_score(power, mask)
        power[8, 8] *= 100
        high = local_score(power, mask)
        self.assertGreater(high[8, 8], low[8, 8]+2.)
        self.assertTrue(np.isfinite(high[8, 8]))


if __name__ == "__main__":
    unittest.main()
