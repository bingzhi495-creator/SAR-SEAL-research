import unittest

import numpy as np

from ranks import split_metrics


class CrossPolModes(unittest.TestCase):
    def test_second_mode_only_improves_when_it_recurs(self):
        rng = np.random.default_rng(8271)
        a = rng.normal(size=(64, 2)) + 1j * rng.normal(size=(64, 2))
        pulse, _ = np.linalg.qr(a)
        a = np.zeros((64, 9), complex)
        b = np.zeros_like(a)
        a[:, (1, 2)] = pulse * (2.0, 1.0)
        b[:, (4, 7)] = pulse * (1.5, 0.75)
        inherited = split_metrics(a, b, a, b)
        self.assertAlmostEqual(inherited["tested_second_real"], 0.2)
        self.assertAlmostEqual(inherited["rank2_over_rank1_gain"], 1 / 17)
        missing = b.copy()
        missing[:, 7] = 0
        self.assertLess(split_metrics(a, b, a, missing)["rank2_over_rank1_gain"], 0)
        transformed = split_metrics(a * (2 - 1j), b * (.3 + 1j),
                                    a * (2 - 1j), b * (.3 + 1j))
        for key in inherited:
            self.assertAlmostEqual(inherited[key], transformed[key])


if __name__ == "__main__":
    unittest.main()
