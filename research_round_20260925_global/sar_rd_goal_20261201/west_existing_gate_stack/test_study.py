import unittest

import numpy as np

from study import choices


class CombinedMasksTest(unittest.TestCase):
    def test_missing_evidence_and_masks_use_registered_positions(self):
        failures = np.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 1, 1, 0, 0]], bool)
        narrow = np.array([1, 0, 1], bool)
        masks = choices(failures, narrow)
        self.assertEqual(masks["either"].tolist(), [True, True, True])
        self.assertEqual(masks["both"].tolist(), [False, False, True])
        self.assertEqual(masks["vote2"].tolist(), [False, False, True])
        self.assertEqual(masks["baseline"].tolist(), [False, False, False])


if __name__ == "__main__":
    unittest.main()
