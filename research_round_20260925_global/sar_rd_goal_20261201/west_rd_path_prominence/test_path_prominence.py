import unittest

import numpy as np

from path_prominence import saddle_prominence, radius_permutation


class SaddleTest(unittest.TestCase):
    def test_prominence_distinguishes_4_connected_path_at_fixed_histogram(self):
        x = np.zeros((2, 5, 5))
        x[:, 2, 2] = 9
        x[:, 2, 4] = 8
        x[0, 2, 3] = 7
        x[1, 1, 2] = 7
        np.testing.assert_array_equal(saddle_prominence(x), [2, 9])
        perm = radius_permutation(271)
        np.testing.assert_array_equal(((np.indices((5,5)) - 2)**2).sum(0).ravel()[perm],
                                      ((np.indices((5,5)) - 2)**2).sum(0).ravel())


if __name__ == "__main__":
    unittest.main()
