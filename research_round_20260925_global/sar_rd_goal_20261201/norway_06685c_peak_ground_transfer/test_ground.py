import unittest

import numpy as np

from transfer import residual_winners


class ResidenceTest(unittest.TestCase):
    def test_integer_peak_location_is_label_independent_and_wraps_frequency(self):
        distances = np.array([300., 300.2, 301.])
        folded = np.array([63.8, .7, 60.])
        result = residual_winners(300, 0, distances, folded, 1.)
        self.assertEqual([k for k,_ in result], [1, 0, 0])
        self.assertAlmostEqual(result[1][1], .04, places=10)
