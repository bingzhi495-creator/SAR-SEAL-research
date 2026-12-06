import unittest
import numpy as np

from study import flank_support


class FlankSupportTest(unittest.TestCase):
    def test_broad_transient_matches_actual_quarter(self):
        mass = np.ones((1, 4, 17))
        mass[:, 2, :5] = 3
        mass[:, 2, 12:] = 2
        self.assertEqual(flank_support(mass).tolist(), [[2., 3., 1., 1., 3., 2.]])

    def test_one_flank_and_wrong_time_are_separable(self):
        mass = np.ones((1, 4, 17))
        mass[:, 3, :5] = 9
        mass[:, 0, 12:] = 3
        scales = np.linspace(1e-4, 1e4, 17)
        want = [[1., 9., 1., 3., 9., 1.]]
        np.testing.assert_allclose(flank_support(mass), want)
        np.testing.assert_allclose(flank_support(mass * scales), want)


if __name__ == "__main__":
    unittest.main()
