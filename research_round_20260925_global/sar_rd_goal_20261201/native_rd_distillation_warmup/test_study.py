from math import ceil
import unittest

from study import ramp


class DistillationRampTest(unittest.TestCase):
    def test_first_last_and_post_warmup_weights(self):
        weights = ramp(137, 1713)
        self.assertEqual(len(weights), 1713)
        self.assertEqual(weights[0], .25 / 30)
        self.assertEqual(weights[ceil(137 / 24) - 1], .25 / 30)
        self.assertEqual(weights[ceil(137 / 24)], .25 * 2 / 30)
        self.assertEqual(weights[ceil(29 * 137 / 24) - 1], .25 * 29 / 30)
        self.assertEqual(weights[ceil(29 * 137 / 24)], .25)
        self.assertEqual(weights[-1], .25)

    def test_fold_edge_is_monotone(self):
        weights = ramp(106, 100)
        self.assertEqual(weights, tuple(sorted(weights)))
        self.assertEqual(weights[ceil(17 * 106 / 24)], .25 * 18 / 30)


if __name__ == "__main__":
    unittest.main()
