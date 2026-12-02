"""Keep the coastline fit independent of any bright central target."""
import unittest

import numpy as np
from scipy.special import expit

from rd_template import X, fit_templates


class CoastalTemplate(unittest.TestCase):
    def test_aligned_land_step_wins_and_center_is_held_out(self):
        signed = np.array([-40.])
        xy = np.array([[-40., 0.]])  # Candidate is landward, nearest shore is west.
        known = 2.5 * expit((20 * X + 40) / 60.)
        observation = known[None].astype("f4")
        mask = np.ones(observation.shape, bool)
        first = fit_templates(observation, mask, signed, xy)
        self.assertTrue(first["ready"][0])
        self.assertGreater(first["gain"][0, 0], .99)
        self.assertGreater(first["gain"][0, 0], first["gain"][0, 1])
        observation[0, 9, 9] += 10
        second = fit_templates(observation, mask, signed, xy)
        np.testing.assert_array_equal(first["gain"], second["gain"])
        self.assertGreater(first["penalty"][0, 0], second["penalty"][0, 0])

    def test_missing_annulus_cannot_trigger_support(self):
        observation = np.zeros((1, 19, 19), np.float32)
        mask = np.zeros(observation.shape, bool)
        mask[:, 9, 9] = True
        record = fit_templates(observation, mask, np.array([30.]), np.array([[30., 0.]]))
        self.assertFalse(record["ready"][0])
        self.assertFalse(record["penalty"].any())


if __name__ == "__main__":
    unittest.main()
