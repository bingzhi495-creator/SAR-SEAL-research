import unittest

import numpy as np

from tail_map import joint_residual, margins, percentile


class LocalTail(unittest.TestCase):
    def test_empirical_tail_with_ties_and_monotone_invariance(self):
        core = np.array([1., 2., 9.])
        ring = np.array([0., 1., 2., 2.])
        measured = percentile(core, ring)
        np.testing.assert_equal(measured, [0.375, 0.75, 1.])
        np.testing.assert_equal(measured, percentile(4 * core + 7, 4 * ring + 7))

    def test_joint_tail_retains_location_beyond_radial_marginals(self):
        core = np.zeros((5, 5))
        core[0, 2] = core[2, 2] = .7
        same = joint_residual(core, core)
        rotated = joint_residual(core, np.rot90(core))
        self.assertGreater(same, 0.)
        self.assertLess(rotated, 0.)
        radial = np.maximum(abs(np.arange(-2, 3)[:, None]), abs(np.arange(-2, 3)[None]))
        self.assertAlmostEqual(joint_residual(core, radial), 0.)

    def test_one_background_can_veto_persistence(self):
        core = np.ones((5, 5))
        rings = [np.zeros(10), np.ones(10), np.zeros(10)]
        near, stay = margins(core, rings, .85)
        np.testing.assert_allclose(near, np.ones((5, 5)))
        np.testing.assert_allclose(stay, np.zeros((5, 5)))


if __name__ == "__main__":
    unittest.main()
