"""Small controls for exact dominance and two-dimensional score thresholds."""

from itertools import product
import unittest
import numpy as np
from scipy.sparse import csr_matrix

from dominance import dominators, matched, monotone_bound, rectangular


class KnownNegativeBounds(unittest.TestCase):
    def test_ties_block_as_many_as_stronger_confirmed_nonships(self):
        score = np.array([[8, 8], [7, 9], [6, 6], [8, 8], [9, 8]])
        role = np.array(["known_ship_neighbor"] * 3 + ["explicit_nonship"] * 2)
        edges = csr_matrix((np.ones(3), (range(3), [0, 0, 1])), shape=(5, 2))
        day = np.repeat("A", 5)
        np.testing.assert_array_equal(dominators(score, role == "explicit_nonship"), [2, 0, 2, 2, 1])
        result = monotone_bound(score, role, day, edges, budget=1, target=2)
        self.assertEqual(result["global_monotone_ship_match_upper"], 1)
        self.assertEqual(result["near_80pct_necessary_budget"]["necessary_explicit_budget"], 2)

    def test_rectangular_scan_equals_exhaustive_search(self):
        rng = np.random.default_rng(51)
        score = rng.integers(0, 5, size=(24, 2))
        role = np.array(["known_ship_neighbor"] * 10 + ["explicit_nonship"] * 6 + ["unmatched"] * 8)
        count = role != "known_ship_neighbor"
        edges = csr_matrix((np.ones(10), (range(10), rng.integers(0, 5, 10))), shape=(24, 5))
        for budget in (0, 1, 3, 20):
            possible = []
            for x, y in product(range(6), repeat=2):
                accepted = (score[:, 0] >= x) & (score[:, 1] >= y)
                if count[accepted].sum() <= budget:
                    possible.append(matched(edges, accepted))
            self.assertEqual(rectangular(score, role, np.repeat("A", 24), edges, budget, count)[
                "max_known_ship_matches"], max(possible))


if __name__ == "__main__":
    unittest.main()
