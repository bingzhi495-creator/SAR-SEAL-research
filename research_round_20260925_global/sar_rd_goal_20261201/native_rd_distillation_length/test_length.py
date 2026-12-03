import unittest

import numpy as np

from length import exposures, shared_batches
from train import BATCH, STEPS
from models import balanced_batches


class TrainingLengthTest(unittest.TestCase):
    def test_full_fit_exposure_counts(self):
        self.assertEqual(exposures(137), (180, 1713, 2855))

    def test_same_prefix_and_balance_in_both_lengths(self):
        roles = np.repeat([0, 1], [44, 93])
        short, medium, long = exposures(len(roles))
        short_batches = shared_batches(roles, 11, short)
        medium_batches = shared_batches(roles, 11, medium)
        long_batches = shared_batches(roles, 11, long)
        np.testing.assert_array_equal(short_batches, balanced_batches(roles, 11, STEPS, BATCH))
        np.testing.assert_array_equal(medium_batches, long_batches[:medium])
        np.testing.assert_array_equal(roles[long_batches].sum(axis=1), np.full(long, BATCH // 2))


if __name__ == "__main__":
    unittest.main()
