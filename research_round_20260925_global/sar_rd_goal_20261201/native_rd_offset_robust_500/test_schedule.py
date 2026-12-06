"""Check that longer augmentation keeps the full short-run exposure prefix."""
import unittest

import numpy as np

from duration import make_schedule


class ExtendedScheduleTest(unittest.TestCase):
    def test_500_schedule_keeps_300_prefix_for_all_inputs(self):
        roles = np.array([1] * 93 + [0] * 44, dtype=np.int32)
        availability = np.ones((137, 5), dtype=bool)
        availability[::4, 3:] = False
        old_batches, old_shift = make_schedule(availability, roles, 11, 300)
        longer_batches, longer_shift = make_schedule(availability, roles, 11, 500)
        self.assertEqual(old_batches.shape, (1713, 24))
        self.assertEqual(longer_batches.shape, (2855, 24))
        prefix = slice(len(old_batches))
        np.testing.assert_array_equal(longer_batches[prefix], old_batches)
        np.testing.assert_array_equal(longer_shift[prefix], old_shift)
        self.assertTrue(availability[longer_batches, longer_shift].all())


if __name__ == "__main__":
    unittest.main()
