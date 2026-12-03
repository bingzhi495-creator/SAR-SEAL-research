import unittest

import numpy as np

from static_coordinate import mechanism


class PredictionTest(unittest.TestCase):
    def test_location_transfer_and_independent_channel_phase(self):
        phase = np.exp(2j * np.pi * np.arange(256) / 4)
        x = np.tile(phase, (2, 9, 1))
        x[:, 0, :] = 1
        metric = mechanism(x)
        self.assertAlmostEqual(metric["transfer"], 1.)
        self.assertAlmostEqual(metric["own"], 1.)
        self.assertAlmostEqual(metric["reflected"], 0.)
        self.assertAlmostEqual(metric["nominal"], 0.)
        y = x * np.exp(1j * np.array([.7, 1.6])[:, None, None])
        np.testing.assert_allclose([metric[k] for k in ("transfer", "own", "reflected", "nominal")], [mechanism(y)[k] for k in ("transfer", "own", "reflected", "nominal")], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
