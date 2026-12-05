"""Compare a stable Doppler tone with a tone that moves between halves."""
import unittest

import numpy as np

from study import half_scores


class HalfWindowTest(unittest.TestCase):
    def test_holdout_uses_the_other_half_and_the_same_support(self):
        pulse = np.arange(32)
        stable = np.ones((2, 32, 17), dtype=np.complex128)
        changed = stable.copy()
        stable[:, :, 8] += 3 * np.exp(2j * np.pi * 5 * pulse / 32)
        changed[0, :, 8] += 3 * np.exp(2j * np.pi * 5 * pulse / 32)
        changed[1, :, 8] += 3 * np.exp(2j * np.pi * 13 * pulse / 32)
        scores = half_scores(np.stack((stable.reshape(64, 17), changed.reshape(64, 17))))
        self.assertGreater(scores[0, 0], scores[1, 0])
        self.assertGreater(scores[0, 0], scores[0, 1])
        self.assertGreaterEqual(scores[1, 3], scores[1, 2])
        np.testing.assert_allclose(half_scores(stable[::-1].reshape(1, 64, 17)), scores[:1])
        np.testing.assert_allclose(half_scores(2j * stable.reshape(1, 64, 17)), scores[:1])


if __name__ == "__main__":
    unittest.main()
