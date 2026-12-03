import unittest

import numpy as np

from aperture_mix import correction, designs, swap


class ApertureChecks(unittest.TestCase):
    def test_true_cross_terms_follow_within_object_changes(self):
        local = np.array([[-2.3752784729003906, 1., 3., 2., 4., 5., 6.]])
        power = np.zeros((1, 4, 4))
        power[0, 2] = [.1, -.1, .2, -.2]
        got = designs(local, power)
        real = got["coupled"]
        self.assertEqual(real.shape, (1, 19))
        expected = np.tanh([2/4, 4/4, 2/4, 4/4]) * np.tanh([.4, -.4, .8, -.8])
        np.testing.assert_allclose(real[0, -4:], expected)
        np.testing.assert_array_equal(real[:, :-4], got["offset"][:, :-4])
        np.testing.assert_array_equal(got["offset"][:, -4:], np.zeros((1, 4)))

    def test_wrong_object_preserves_groups_and_fallback_preserves_scores(self):
        x = np.arange(24).reshape(6, 4)
        ready = np.array([True, True, False, True, True, False])
        z = np.array([.1, .2, .3, 3.1, 3.2, 3.3])
        shuffled = swap(x, ready, z, "20200724")
        np.testing.assert_array_equal(shuffled, x[[1, 0, 2, 4, 3, 5]])
        bases = np.array([[-1., 2., 3.], [-1., 2., 9.]])
        got = correction(bases, np.array([True, False]), np.ones((2, 1)), np.ones(1), 2.)
        np.testing.assert_array_equal(got[:, 1:], bases[:, 1:])
        self.assertGreater(got[0, 0], bases[0, 0])
        np.testing.assert_array_equal(got[1], bases[1])


if __name__ == "__main__":
    unittest.main()

