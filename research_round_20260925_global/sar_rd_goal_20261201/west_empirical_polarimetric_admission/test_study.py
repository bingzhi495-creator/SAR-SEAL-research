import unittest

import numpy as np

from study import arm_features, exchange


class EmpiricalAdmissionTests(unittest.TestCase):
    def test_coincident_high_tail_differs_from_marginals(self):
        center = np.zeros((1, 2, 8))
        backgrounds = np.full((1, 2, 160), -1.)
        backgrounds[..., :24] = 1.
        scores = arm_features(center, ((backgrounds, np.ones((1, 160), bool)),) * 2)
        self.assertLess(scores[0, 0], scores[0, 1])
        self.assertLess(scores[0, 0], scores[0, 2])

    def test_exchange_retains_counts_and_frozen_exclusions(self):
        score = np.array([.3, .1, -.1, .05, -.7])
        accepted = np.array([True, True, False, False, False])
        full = np.array([True, True, True, False, True])
        order = np.array([-1., -1., 1., 1., 1.])
        got = exchange(score, accepted, full, order, 0., .5, .25)
        self.assertEqual(got[0], .1)
        self.assertTrue(got[2] >= 0.)
        self.assertTrue(np.isnan(got[3]))
        self.assertEqual(np.count_nonzero(got >= 0.), 2)


if __name__ == '__main__':
    unittest.main()
