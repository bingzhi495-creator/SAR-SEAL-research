"""Check geometric direction and score support on deterministic synthetic inputs."""
import unittest

import numpy as np

from replay import C, calculate, geometry, local_score, spectrum_at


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

    def test_generated_cphd_target_peaks_at_geometric_doppler_sign(self):
        times = np.arange(64) * .00013
        tx = np.stack((7500 * times, np.zeros_like(times), np.full_like(times, 550000.)), axis=1)
        point = np.array([[1500., 1000., 0.]])
        f0, spacing, samples = 9.6e9, 9000., 256
        fx = f0 + spacing * np.arange(samples)
        lo, hi = np.full(64, fx[0]), np.full(64, fx[-1])
        pvp = {"TxTime": times, "TxPos": tx, "RcvPos": tx, "SRPPos": np.zeros_like(tx),
               "SC0": lo, "SCSS": np.full(64, spacing), "FX1": lo, "FX2": hi,
               "TOA1": np.full(64, -.001), "TOA2": np.full(64, .001)}
        delay = (2 * np.linalg.norm(tx - point, axis=1) - 2 * np.linalg.norm(tx, axis=1)) / C
        for sign in (-1, 1):
            signal = np.exp(sign * 2j * np.pi * delay[:, None] * fx[None, :])
            spectrum = calculate(sign, signal, pvp)
            freq, query, _, _ = geometry(point, pvp, spectrum["centered_carrier_hz"], sign)
            args = spectrum["doppler_hz"], 2. * spectrum["relative_range_m"] / C
            correct = spectrum_at(spectrum["power"], freq, query, *args)
            wrong = spectrum_at(spectrum["power"], -freq, query, *args)
            self.assertGreater(correct[0], 1000 * wrong[0])


if __name__ == "__main__":
    unittest.main()
