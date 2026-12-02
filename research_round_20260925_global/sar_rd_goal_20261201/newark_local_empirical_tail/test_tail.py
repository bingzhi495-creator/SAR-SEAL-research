import unittest
import numpy as np
from experiment import tail_and_q90


class AnnulusTailTest(unittest.TestCase):
    def test_ties_and_stabilizer(self):
        background = np.array([1., 2., 2., 4.])
        tail, normalized, hits = tail_and_q90(background, 2.)
        self.assertEqual(hits, 3)
        self.assertAlmostEqual(tail, -np.log(3.5 / 5))
        self.assertLess(normalized, 0)
        self.assertEqual(tail_and_q90(background, 5.)[2], 0)
        self.assertAlmostEqual(tail_and_q90(background, 5.)[0], -np.log(.5/5))

    def test_gain_preserves_order_and_normalization(self):
        background = np.linspace(1., 8., 144)
        first = tail_and_q90(background, 5.)
        scaled = tail_and_q90(background * 8., 40.)
        np.testing.assert_allclose(first, scaled, atol=1e-13, rtol=0)


if __name__ == "__main__":
    unittest.main()

