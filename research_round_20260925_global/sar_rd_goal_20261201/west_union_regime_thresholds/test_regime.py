"""Reference-free synthetic tests of strict regime calibration and optimistic matching."""
import unittest
from itertools import product

import numpy as np

from regime import Frame, inventory, observed, optimistic, select_calibration


class Graph:
    def __init__(self, associations, ships=4):
        self.neighbors = associations
        self.order = {(0., float(i)): i for i in range(len(associations))}
        self.events = [None] * ships

    def mark(self, values):
        out, used = [], set()
        for score, r, c in values[np.argsort(-values[:, 0], kind="stable")]:
            ix = self.order[r, c]
            refs, otherwise = self.neighbors[ix]
            found = next((ref for ref in refs if ref not in used), None)
            if found is not None:
                used.add(found)
            role = "tp" if found is not None else ("duplicate" if refs else otherwise)
            out.append((score, role, found, ix))
        return out


def frame(score, regime, neighbors, ships=4):
    return Frame(Graph(neighbors, ships), np.c_[score, np.zeros(len(score)), np.arange(len(score))],
                 np.asarray(regime))


class Tests(unittest.TestCase):
    def test_tied_threshold_does_not_split(self):
        f = frame([3, 3, 2], [0, 0, 0], [([0], ""), ([], "explicit_nonship"), ([1], "")])
        inv = inventory({"d": f}, 0, "known")
        self.assertEqual(inv.thresholds, (None, 3., 2.))
        self.assertEqual(inv.furthest(0), None)
        self.assertEqual(inv.furthest(1), 2.)

    def test_oracle_equals_exhaustive_and_strict_tracks_duplicate(self):
        f = frame([4, 3, 2, 9, 8, 7, 6], [0, 0, 0, 1, 1, 1, 1],
                  [([0, 1], ""), ([], "explicit_nonship"), ([2], ""),
                   ([0], ""), ([], "unmatched"), ([3], ""), ([3], "")])
        frames = {"d": f}
        for mode in ("known", "known_and_unmatched"):
            a, b = (inventory(frames, j, mode) for j in range(2))
            all_pairs = list(product(enumerate(a.thresholds), enumerate(b.thresholds)))
            for budget in range(3):
                actual = optimistic(frames, mode, budget, 4)
                want = max(f.capacity((x, y)) for (j, x), (k, y) in all_pairs
                           if a.costs[j] + b.costs[k] <= budget)
                self.assertEqual(actual["ship_match_upper"], want)
                need = min(int(a.costs[j] + b.costs[k]) for (j, x), (k, y) in all_pairs
                           if f.capacity((x, y)) >= 4)
                self.assertEqual(actual["min_cost_for_target"], need)
        self.assertEqual(observed(frames, (2., 6.), 4, 1200)["breakdown"]["duplicate"], 1)
        strict = select_calibration(frames, 4, 1200)["selected"]
        self.assertEqual((strict["tp"], strict["fp"]), (2, 0))


if __name__ == "__main__":
    unittest.main()

