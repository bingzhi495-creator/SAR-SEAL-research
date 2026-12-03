import unittest

import numpy as np

from prototypes import envelope, irredundant


class MonotoneEnvelopeTest(unittest.TestCase):
    def test_monotone_and_dominated_prototype_invariance(self):
        p = np.array([[0., 1.], [1., 1.2], [1., 0.]])
        rows = np.array([[-.3, .1], [1.2, 1.4], [2.0, -.2]])
        np.testing.assert_allclose(envelope(rows, p), envelope(rows, irredundant(p)))
        gain = envelope(rows + .5, p) - envelope(rows, p)
        np.testing.assert_allclose(gain, .5)
        self.assertTrue(np.all(envelope(rows + np.array([.1, 0.]), p) >= envelope(rows, p)))


if __name__ == "__main__":
    unittest.main()
