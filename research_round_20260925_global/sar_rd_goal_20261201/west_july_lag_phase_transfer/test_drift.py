import unittest

import numpy as np

from drift import compare, shuffle
from evaluate import coverage


class LagDrift(unittest.TestCase):
    def test_footprint_membership_accepts_either_corner_direction(self):
        corners = np.array([[0., 0.], [1., .5], [1.5, 2.], [.5, 1.5]])
        points = np.array([[.75, 1.], [0., .5], [1.5, 2.]])
        np.testing.assert_array_equal(coverage(corners, points), [True, False, True])
        np.testing.assert_array_equal(coverage(corners[::-1], points), [True, False, True])

    def test_linear_pair_phase_predicts_heldout_half_with_nonzero_slope(self):
        time = np.arange(32)
        observed = .82 * np.exp(1j * (time[:, None] * .025 + np.array([.3, -1.8])))
        stationary, gain = compare(observed)
        self.assertTrue(np.all(stationary < .93))
        self.assertGreater(gain, .07)
        reversed_stationary, reversed_gain = compare(observed[::-1])
        np.testing.assert_allclose(reversed_stationary, stationary, atol=1e-14)
        self.assertAlmostEqual(reversed_gain, gain)
        self.assertAlmostEqual(compare(np.broadcast_to(observed[0], (32, 2)))[1], 0.)

    def test_joint_shuffle_keeps_stationary_score_and_vector_values(self):
        rng = np.random.default_rng(613)
        a = rng.normal(size=(32, 6))
        b = shuffle(a, rng)
        for x, y in zip(a.reshape(2, 16, 6), b.reshape(2, 16, 6), strict=True):
            self.assertEqual(set(map(tuple, x)), set(map(tuple, y)))
        qa = a[:, (1, 4)] + 1j * a[:, (2, 5)]
        qb = b[:, (1, 4)] + 1j * b[:, (2, 5)]
        np.testing.assert_allclose(compare(qa)[0], compare(qb)[0], atol=1e-14)


if __name__ == "__main__":
    unittest.main()
