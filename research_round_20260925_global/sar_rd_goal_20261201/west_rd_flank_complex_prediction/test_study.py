import unittest
import numpy as np

from study import prediction_scores


class PredictionTest(unittest.TestCase):
    def test_stable_complex_leak_is_predicted_in_unseen_pulses(self):
        rng = np.random.default_rng(526)
        a = rng.normal(size=(4,64,33))+1j*rng.normal(size=(4,64,33))
        a[..., 15] = a[..., 9] * .4 + a[..., 12] * .5j
        a[..., 16] = -.3j * a[..., 20] + a[..., 23] * .8
        a[..., 17] = a[..., 9] - .3 * a[..., 23]
        table, support = prediction_scores(a)
        self.assertTrue(support.all())
        self.assertTrue(np.all(table[:,0] > .96))
        self.assertTrue(np.all(table[:,1:] < .2))

    def test_short_wave_is_unsupported(self):
        _, supported = prediction_scores(np.ones((3,32,33),dtype=complex))
        self.assertFalse(supported.any())


if __name__ == "__main__":
    unittest.main()
