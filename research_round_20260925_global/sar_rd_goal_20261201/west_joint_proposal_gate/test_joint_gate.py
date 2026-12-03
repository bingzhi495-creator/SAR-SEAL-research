"""Compare the threshold sweep and distance construction against enumeration."""
from itertools import product
import unittest

import numpy as np

from joint_gate import DISTANCES, Scene, partner_curves, sweep


def brute(x, y, ship, nonship, budget, target, units):
    maximum, least = 0, None
    for lo, hi in product(set(x), set(y[np.isfinite(y)])):
        take = (x >= lo) & (y >= hi)
        count = len(set(ship[take]) - {-1})
        known = len(set(nonship[take]) - {-1})
        extras = known if units else int(take.sum()) - count
        if extras <= budget:
            maximum = max(maximum, count)
        if count >= target:
            least = extras if least is None else min(extras, least)
    return maximum, least


class GateTests(unittest.TestCase):
    def test_sweep_matches_all_cuts_with_ties_and_duplicates(self):
        rng = np.random.default_rng(4027)
        for _ in range(80):
            n = rng.integers(1, 25)
            x = rng.integers(0, 5, n)
            y = rng.integers(0, 5, n).astype(float)
            y[rng.random(n) < .17] = -np.inf
            ship = rng.integers(-3, 5, n)
            ship = np.maximum(-1, ship)
            nonship = np.maximum(-1, rng.integers(-3, 5, n))
            nonship[ship >= 0] = -1
            budget, target = rng.integers(0, 4), rng.integers(1, 6)
            for units in (False, True):
                self.assertEqual(sweep(x, y, ship, nonship, budget, target, units=units),
                                 brute(x, y, ship, nonship, budget, target, units))

    def test_actual_partner_distance_and_radius_relaxation(self):
        a = Scene(np.array([[0., 0.], [30., 0.], [0., 60.], [0., 120.]]),
                  np.array([2., 1., 1., 2.]), np.array([0, -1, 1, -1]),
                  np.array([-1, 5, -1, 5]))
        b = Scene(np.array([[0., 0.], [45., 0.], [0., 90.], [0., 390.]]),
                  np.array([1., 3., 2., 4.]), np.array([0, -1, 1, -1]),
                  np.array([-1, 5, -1, 5]))
        strong, fixed = partner_curves(a, b)
        distances = np.linalg.norm(a.points[:, None] - b.points[None], axis=2)
        mutual = distances.argmin(axis=0)[distances.argmin(axis=1)] == np.arange(len(a.points))
        for i, r in enumerate(DISTANCES):
            expected = np.max(np.where(distances <= r, b.scores, -np.inf), axis=1)
            other = distances.argmin(axis=1)
            strict = np.where(mutual & (distances.min(axis=1) <= r), b.scores[other], -np.inf)
            np.testing.assert_equal(strong[i], expected)
            np.testing.assert_equal(fixed[i], strict)
            if i:
                relaxed = np.where(a.ship >= 0, strong[i], strong[i - 1])
                for inside in (DISTANCES[i - 1], (r + DISTANCES[i - 1]) / 2., r):
                    actual = np.max(np.where(distances <= inside, b.scores, -np.inf), axis=1)
                    ships, needed = brute(a.scores, actual, a.ship, a.nonship, 0, 2, True)
                    upper, lower = sweep(a.scores, relaxed, a.ship, a.nonship, 0, 2, units=True)
                    self.assertGreaterEqual(upper, ships)
                    if needed is not None:
                        self.assertLessEqual(lower, needed)


if __name__ == "__main__":
    unittest.main()
