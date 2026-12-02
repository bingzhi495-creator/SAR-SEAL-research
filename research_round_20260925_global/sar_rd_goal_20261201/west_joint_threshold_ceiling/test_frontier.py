"""Independent small-set checks for tied scores, missing windows and matching."""
from itertools import product
import unittest

import numpy as np

from audit import EXPLICIT, IGNORE, SHIP, UNKNOWN, Frontier, Scene, dominance_at, dominance_costs


def exhaustive_matching(rows, used=frozenset()):
    if not rows:
        return 0
    return max([exhaustive_matching(rows[1:], used)] + [
        1 + exhaustive_matching(rows[1:], used | {ship}) for ship in rows[0] if ship not in used
    ])


def toy(rng, n=8):
    rd = rng.integers(-1, 3, n).astype(float)
    focus = rng.integers(-1, 3, n).astype(float)
    kind = rng.choice([SHIP, EXPLICIT, UNKNOWN, IGNORE], n)
    complete = rng.random(n) > .25
    neighbors = tuple(tuple(rng.choice(3, size=rng.integers(1, 3), replace=False)) if k == SHIP else () for k in kind)
    return rd, focus, kind, complete, neighbors


class AuditTest(unittest.TestCase):
    def test_rectangle_matches_all_breakpoints(self):
        rng = np.random.default_rng(614)
        for _ in range(125):
            rd, measured, kind, complete, neighbors = toy(rng)
            definite = np.isin(kind, (EXPLICIT, UNKNOWN))
            for missing in (-np.inf, np.inf):
                focus = np.where(complete, measured, missing)
                frontier = Frontier(rd, focus, kind, neighbors, 3)
                expected = [0] * 9
                for x, y in product(np.unique(rd), np.r_[-np.inf, np.unique(measured[complete])]):
                    accept = (rd >= x) & (focus > y)
                    cost = np.count_nonzero(accept & definite)
                    score = exhaustive_matching(tuple(neighbors[i] for i in np.flatnonzero(accept & (kind == SHIP))))
                    for cap in range(cost, 9):
                        expected[cap] = max(expected[cap], score)
                self.assertEqual([frontier.at(cap)[0] for cap in range(9)], expected)
                for target in range(1, 4):
                    minimum = next((i for i, n in enumerate(expected) if n >= target), None)
                    self.assertEqual(frontier.minimum_for(target), minimum)

    def test_dominance_bounds_all_monotone_acceptance_masks(self):
        rng = np.random.default_rng(418)
        for _ in range(50):
            rd, focus, kind, complete, neighbors = toy(rng, n=7)
            source = Scene('toy', rd, {'labelled': focus}, complete, kind, neighbors, 3, 0., None, None, None, None)
            measured_focus = np.where(complete, focus, 0.)
            dominates = ((rd[None, :] >= rd[:, None]) & (measured_focus[None, :] >= measured_focus[:, None])
                         & (complete[None, :] == complete[:, None]))
            definite = np.isin(kind, (EXPLICIT, UNKNOWN))
            for policy in ('reject', 'separate_rd_fallback'):
                table = dominance_costs([source], 'labelled', policy)
                for mask in product((False, True), repeat=len(rd)):
                    accept = np.asarray(mask)
                    if policy == 'reject' and (accept & ~complete).any():
                        continue
                    if np.any(dominates[accept] & ~accept[None, :]):
                        continue
                    actual = exhaustive_matching(tuple(neighbors[i] for i in np.flatnonzero(accept & (kind == SHIP))))
                    cost = np.count_nonzero(accept & definite)
                    self.assertLessEqual(actual, dominance_at(table, cost))


if __name__ == '__main__':
    unittest.main()
