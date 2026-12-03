import unittest

import numpy as np

from concordance import compare


class LocalConcordance(unittest.TestCase):
    def test_aligned_ranks_recover_expected_relation_after_nuisance_projection(self):
        rng = np.random.default_rng(342)
        a = np.zeros((32, 6))
        a[:, 0] = rng.normal(size=32)
        a[:, 3] = 2 + 3 * a[:, 0]
        a[:, 1] = .5
        a[:, 4] = .3
        scores, support = compare(a)
        self.assertEqual(support, 4)
        self.assertAlmostEqual(scores[0], 1)
        self.assertLess(max(scores[1:]), .95)
        a[:, 3] *= -1
        self.assertAlmostEqual(compare(a)[0][0], -1)

    def test_uniform_shift_and_per_channel_constant_phase_do_not_change_scores(self):
        rng = np.random.default_rng(865)
        a = rng.normal(size=(32, 6)) * .2
        b = a.copy()
        for j, theta in ((0, .346), (3, -2.746)):
            b[:, j] += np.repeat([7., -31., 55., -63.], 8)
            q = (a[:, j + 1] + 1j * a[:, j + 2]) * np.exp(1j * theta)
            b[:, j + 1], b[:, j + 2] = q.real, q.imag
        np.testing.assert_allclose(compare(a)[0], compare(b)[0], atol=1.e-14)

    def test_constant_rank_has_no_common_support(self):
        scores, support = compare(np.ones((32, 6)))
        self.assertEqual(support, 0)
        self.assertTrue(np.isnan(scores).all())


if __name__ == "__main__":
    unittest.main()
