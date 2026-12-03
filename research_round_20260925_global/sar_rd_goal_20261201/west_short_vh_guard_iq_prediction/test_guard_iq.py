import unittest

import numpy as np

from guard_iq import estimates


class ComplexGuardTest(unittest.TestCase):
    def test_simultaneous_shared_waveform_and_gain_invariance(self):
        r = np.random.default_rng(17)
        x = r.normal(size=(2, 64, 17)) + 1j * r.normal(size=(2, 64, 17))
        x[0, :, 7:10] = x[0, :, 0, None] * (1 + 1j)
        scores = estimates(x)
        self.assertGreater(scores[0, 2], .6)
        self.assertGreater(scores[0, 2] - scores[0, 1], .5)
        self.assertGreater(scores[0, 2], scores[1, 2])
        np.testing.assert_allclose(estimates(.1j * x), scores, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
