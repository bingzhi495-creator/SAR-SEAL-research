"""Independent static, differential path and nuisance projection checks."""

import unittest

import numpy as np

from geometry_motion import differential, enu, motion_singular_values, solve


class TestRangeProfile(unittest.TestCase):
    def setUp(self):
        self.anchor = np.array([6378137., 0., 0.])
        self.basis = enu(self.anchor)
        self.time = np.linspace(-4., 4., 33)
        trajectory = self.anchor + np.column_stack((
            np.full(len(self.time), 500000.), 7500. * self.time, np.full(len(self.time), 280000.)
        ))
        self.tx = trajectory
        self.rx = trajectory + np.array([0., 13., 0.])
        self.sensor = np.stack([self.tx, self.rx])

    def test_zero_and_known_static_offsets(self):
        mask = np.arange(len(self.time))
        offset = np.array([71., -58.])
        fixed = self.anchor + offset @ self.basis[:2]
        truth = np.broadcast_to(fixed, (len(self.time), 3))
        found, err = solve(self.sensor, truth, self.anchor, self.basis, mask,
                           ((-120., -120.), (120., 120.)))
        np.testing.assert_allclose(found, offset, atol=1e-7, rtol=0)
        assert np.max(abs(err)) < 1e-10
        motionless = np.broadcast_to(self.anchor, truth.shape)
        found, err = solve(self.sensor, motionless, self.anchor, self.basis, mask,
                           ((-120., -120.), (120., 120.)))
        np.testing.assert_array_equal(found, np.zeros(2))
        np.testing.assert_array_equal(err, np.zeros(len(mask)))

    def test_equivalent_path_and_gradient(self):
        truth = self.anchor + self.time[:, None] * (np.array([3., -4.]) @ self.basis[:2])
        offset = self.anchor + np.array([-78., 123., 45.]) @ self.basis
        value, grad = differential(self.sensor, truth, offset, self.basis)
        direct = np.mean(np.linalg.norm(self.sensor-offset, axis=2) -
                         np.linalg.norm(self.sensor-truth, axis=2), axis=0)
        np.testing.assert_allclose(value, direct, atol=2e-9, rtol=0.)
        step = .01
        for k in range(3):
            v = self.basis[k] * step
            centered = (differential(self.sensor, truth, offset + v, self.basis)[0] -
                        differential(self.sensor, truth, offset - v, self.basis)[0]) / (2 * step)
            np.testing.assert_allclose(centered, grad[:, k], atol=3e-8, rtol=0.)

    def test_free_nuisance_cannot_increase_linearized_discrimination(self):
        pvp = dict(TxTime=self.time, RcvTime=self.time, TxPos=self.tx, RcvPos=self.rx)
        result = motion_singular_values(pvp, self.anchor, self.basis, 0.)
        rows = np.array([x["residual_rms_metres_per_m_per_s"] for x in result.values()])
        assert np.all(np.diff(rows, axis=0) < 1e-12)
        assert result["known_position"]["nuisance_rank"] == 0


if __name__ == "__main__":
    unittest.main()
