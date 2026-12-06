import unittest

import numpy as np

from steer import powers


class SteeringTest(unittest.TestCase):
    def test_matching_phase_improves_a_disjoint_linear_chirp(self):
        t = (np.arange(64) - 31.5) * 0.001
        mag = .19 + 150 * t + 12750 * t**2
        raw = np.repeat(np.exp(2j * np.pi * mag)[:, None], 5, axis=1)
        hz = (150 + 25500 * t)[:, None]
        cells = np.repeat([[1.8]], len(t), axis=0)
        response = powers(raw, cells, hz, t, [1.8], [150.0])
        self.assertAlmostEqual(float(response['signed_tracked'][0]), 1.0, places=13)
        self.assertGreater(float(response['signed_tracked'][0]), 5 * float(response['signed_center'][0]))
        self.assertGreater(float(response['signed_tracked'][0]), 5 * float(response['opposite_tracked'][0]))


if __name__ == '__main__':
    unittest.main()
