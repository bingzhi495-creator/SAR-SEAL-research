"""Small analytic examples for the same-location and reflected history reads."""

import unittest
import numpy as np

from features import evidence


def grid():
    axis = np.arange(-160, 161, 20)
    inner = [(x, y) for x in axis for y in axis if x*x + y*y <= 160*160]
    angle = np.arange(24)*2*np.pi/24
    rings = [(r*np.cos(t), r*np.sin(t)) for r in (240, 300, 360) for t in angle]
    return np.array(inner + rings)


class ChangeEvidence(unittest.TestCase):
    def test_current_value_kept_in_two_historical_positions(self):
        positions = grid()
        x = np.zeros((3, 1, len(positions)))
        x[2, 0, np.all(positions == [80, 0], axis=1)] = 12
        x[0, 0, np.all(positions == [40, 0], axis=1)] = 10
        x[1, 0, np.all(positions == [80, 40], axis=1)] = 8
        r = evidence(x, positions)
        self.assertTrue(r["ready"][0])
        for field, expected in (("current_strength", 12), ("past_persistence", 8),
                                ("past_persistence_mirror", 0), ("novelty", 2),
                                ("novelty_mirror", 12), ("center_novelty", 0),
                                ("mirror_separation_m", 160)):
            self.assertAlmostEqual(r[field][0], expected)

    def test_local_support_is_required_in_both_reflected_windows(self):
        positions = grid()
        x = np.zeros((3, 1, len(positions)))
        x[2, 0, np.all(positions == [80, 0], axis=1)] = 12
        for point in ([60, 0], [100, 0], [80, 20], [80, -20]):
            x[0, 0, np.all(positions == point, axis=1)] = np.nan
        r = evidence(x, positions)
        self.assertGreaterEqual(r["disk_fraction"][0], .9)
        self.assertLess(r["local_fraction"][0], .9)
        self.assertFalse(r["ready"][0])
        self.assertTrue(np.isnan(r["novelty_mirror"][0]))

    def test_homogeneous_fields_and_missing_central_measurement(self):
        positions = grid()
        x = np.broadcast_to(np.array([10., -17., 6.])[:, None, None],
                            (3, 2, len(positions))).copy()
        x[0, 1, np.all(positions == 0, axis=1)] = np.nan
        r = evidence(x, positions)
        np.testing.assert_array_equal(r["ready"], [True, False])
        for field in ("current_strength", "past_persistence", "novelty", "novelty_mirror"):
            self.assertEqual(r[field][0], 0.)
            self.assertTrue(np.isnan(r[field][1]))


if __name__ == "__main__":
    unittest.main()

