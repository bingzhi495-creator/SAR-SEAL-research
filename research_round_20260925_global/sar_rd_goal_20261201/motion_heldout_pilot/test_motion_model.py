"""Analytic geometry checks before any historical radar comparisons."""
import unittest

import numpy as np

from motion_model import equivalent_start, state, coherent_power, path_range


class ModelTest(unittest.TestCase):
    def test_motion_and_static_share_range_and_rate_at_training_clock(self):
        sensor = np.array([[10_000., -500., 7_000.], [10_001., -498., 7_002.]])
        speed = np.array([[2., 200., 15.], [2., 200., 15.]])
        anchor = np.array([50., 32., 0.])
        basis = np.eye(3)[:2]
        motion = np.array([2., -4., 0.])
        moved = equivalent_start(anchor, motion, basis, sensor, speed)
        np.testing.assert_allclose(state(anchor, np.zeros(3), sensor, speed), state(moved, motion, sensor, speed), atol=1e-6)
        self.assertGreater(np.linalg.norm(moved-anchor), 1.)

    def test_heldout_ranges_and_phase_favor_actually_moving_target(self):
        t = np.linspace(2., 2.01, 16)
        sensor = np.column_stack([1_000. + 20 * t, np.zeros(len(t)), np.full(len(t), 900.)])
        pvp = dict(TxTime=t, TxPos=sensor, RcvPos=sensor, SRPPos=np.zeros_like(sensor))
        xyz = np.zeros(3)
        v = np.array([4., 0., 0.])
        relative = path_range(xyz[None], v[None], pvp, 0.)[0]
        bins = np.arange(-32., 32.01, .1)
        frequency = 1.e8
        wave = np.sinc((bins[None] - relative[:, None])/ .15) * np.exp(2j*np.pi*frequency*relative[:, None]/299792458.)
        data = dict(relative_range_m=bins/2, centered_carrier_hz=frequency, range_compressed=wave)
        a = coherent_power(xyz[None], v[None], pvp, data, 1, 0.)[0]
        b = coherent_power(xyz[None], np.zeros_like(v[None]), pvp, data, 1, 0.)[0]
        self.assertGreater(a, 10*b)


if __name__ == "__main__":
    unittest.main()
