import unittest
import numpy as np
from shape import describe


class ShapeTest(unittest.TestCase):
    def test_isotropic_peak_and_axis_swap(self):
        square = np.ones((5, 5))
        square[2, 2] = 10.
        result = describe(square, (1., 0.))
        self.assertGreater(result["contrast_db"], 0.)
        self.assertEqual(result["elongation"], 0.)
        square[2, 1:4] = 10.
        radial = describe(square, (1., 0.))
        lateral = describe(square, (0., 1.))
        self.assertAlmostEqual(radial["elongation"], 1.)
        self.assertAlmostEqual(radial["range_anisotropy"], -lateral["range_anisotropy"])
        self.assertEqual(radial["spread_m"], lateral["spread_m"])


if __name__ == "__main__":
    unittest.main()
