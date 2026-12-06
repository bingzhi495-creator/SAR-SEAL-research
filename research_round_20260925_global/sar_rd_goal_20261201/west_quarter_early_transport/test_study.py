import unittest
import numpy as np

from study import compare_rules


class QuarterTransferRulesTest(unittest.TestCase):
    def test_wrapped_time_control_and_missing_support(self):
        mass = np.ones((2, 4, 17))
        mass[:, 0, :5] = 3
        mass[:, 3, 12:] = 2
        loss = np.array([7., np.nan])
        results = compare_rules(loss, mass)
        self.assertEqual(results[0].tolist(), [True, True, False, False, False, False])
        self.assertFalse(results[1].any())


if __name__ == "__main__":
    unittest.main()
