"""Verify matched local-search support and a shifted Doppler control."""
import unittest

import numpy as np

from study import local_scores


class LocalScoreTest(unittest.TestCase):
    def test_local_scores_reward_the_same_peak_and_keep_a_fixed_control(self):
        x = np.zeros((2, 64, 17), dtype=np.float32)
        x[:, 10, 8] = 1
        x[1, 10, :4] = .3
        x[1, 10, -4:] = .3
        z = local_scores(x)
        self.assertGreater(z[0, 0], z[1, 0])
        self.assertGreater(z[0, 1], z[1, 1])
        self.assertAlmostEqual(z[0, 2], z[1, 2])
        np.testing.assert_allclose(local_scores(np.roll(x, 9, axis=1)), z)


if __name__ == "__main__":
    unittest.main()
