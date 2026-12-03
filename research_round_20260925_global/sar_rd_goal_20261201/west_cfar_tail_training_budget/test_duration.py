"""Check equivalence of the training checkpoints and the old optimizer."""
import unittest

import numpy as np
import torch

from duration import ORIGINAL, checkpoints


class CheckpointChecks(unittest.TestCase):
    def test_original_optimizer_equivalence(self):
        torch.set_num_threads(1)
        rows = np.random.default_rng(229).normal(size=(20, 6))
        roles = np.repeat([1, 2], 10)
        for tail in (False, True):
            weights, old_stats = ORIGINAL["fit_weights"](rows, roles, tail)
            states = checkpoints(rows, roles, tail, stages=(60, 240))
            np.testing.assert_array_equal(states[240][0], weights)
            self.assertEqual(states[240][1], old_stats)
            self.assertGreaterEqual(states[240][2]["training_gap_upper_bound"], 0.)
            self.assertLessEqual(states[240][1]["penalized_loss"], states[60][1]["penalized_loss"] + 1e-12)


if __name__ == "__main__":
    unittest.main()
