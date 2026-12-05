"""Check nearest proposal agreement without allocating a new detection center."""
import unittest

import numpy as np

from study import local_best


class VoteTest(unittest.TestCase):
    def test_radius_uses_best_original_rank_and_empty_is_zero(self):
        source = np.array([[5., 0., 0.], [4., 0., 5.], [3., 0., 12.]])
        center = np.array([[0., 3.], [0., 10.], [30., 30.]])
        values = local_best(source, center, radius=3)
        np.testing.assert_allclose(values, [1., 1/3, 0.])


if __name__ == "__main__":
    unittest.main()
