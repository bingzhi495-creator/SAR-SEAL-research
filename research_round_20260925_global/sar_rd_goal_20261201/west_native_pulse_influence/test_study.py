from unittest import TestCase, main

import numpy as np

from study import influence


class PulseInfluenceTest(TestCase):
    def test_clipped_tone_and_single_impulse(self):
        idx = np.arange(64)
        tone = np.exp(2j*np.pi*9*idx/128)
        burst = tone.copy()
        burst[-28] *= 25
        z = np.vstack((tone, burst))
        scores = influence(z)
        np.testing.assert_allclose(scores[0], 1., rtol=0, atol=5e-15)
        self.assertGreater(scores[1,1], .999)
        self.assertLess(scores[1,0], .25)
        self.assertLess(scores[1,2], .3)
        self.assertLess(scores[1,3], .3)
        np.testing.assert_allclose(influence(z*(2-3j)),scores, rtol=0, atol=5e-15)

    def test_zero_or_wrong_length_never_qualifies(self):
        with self.assertRaises(ValueError):
            influence(np.zeros((1,32), complex))
        with self.assertRaises(ValueError):
            influence(np.zeros((1,64), complex))


if __name__ == "__main__":
    main()
