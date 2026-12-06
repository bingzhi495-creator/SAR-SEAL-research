"""Check exact spectral and coordinate controls without archive access."""
import unittest

import numpy as np

import study


class SidebandTests(unittest.TestCase):
    def test_same_and_mirrored_sign(self):
        rng = np.random.default_rng(221)
        half = rng.normal(0, .02, (2, 32, 17)) + 1j*rng.normal(0, .02, (2, 32, 17))
        tone = np.exp(2j*np.pi*np.arange(32)*12/128)
        half[:, :, 7:10] += tone[None, :, None]
        mirrored = half.copy()
        mirrored[1] = mirrored[1].conj()
        original, reversed_second = study.measure(np.stack((half.reshape(64, 17), mirrored.reshape(64, 17))))
        self.assertGreater(original[0], 10)
        self.assertEqual(original[1], 0)
        self.assertEqual(reversed_second[0], 0)
        np.testing.assert_allclose(original[[0, 2, 3]], reversed_second[[1, 2, 3]], atol=1e-12)
        np.testing.assert_allclose(study.measure(half.reshape(1, 64, 17)*3), original[None], atol=1e-12)

    def test_role_aligned_to_coordinates_after_sorting(self):
        class Graph:
            order = {(5, 7): 18, (2, 0): 3}

            def mark(self, high):
                return [(1., "tp", 1, 3), (.9, "explicit_nonship", None, 18)]

        high = np.array([[.9, 5, 7], [1., 2, 0.]])
        diag = study.diagnostics(Graph(), high, np.array([[0., 4., 4., 5.], [4., 0., 4., 5.]]),
                                 np.ones(2, dtype=int))
        self.assertEqual(diag["same_support"]["same_sign"]["auc_ship"], 1.)
        self.assertEqual(diag["same_support"]["mirror_second"]["auc_ship"], 0.)
        self.assertEqual(diag["matched_pairs"]["pairs"], 1)


if __name__ == "__main__":
    unittest.main()
