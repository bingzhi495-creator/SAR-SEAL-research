"""Compare the shared-budget matcher with complete enumeration on small banks."""
from itertools import combinations
import unittest

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from closure import shared_curve


def brute(sets, graph, budget):
    universe = sorted(set().union(*sets))
    out = []
    for n in range(budget + 1):
        best = 0
        for pick in combinations(universe, min(n, len(universe))):
            keep = [k for k, needed in enumerate(sets) if needed <= set(pick)]
            if keep:
                score = int((maximum_bipartite_matching(graph[keep], perm_type="column") >= 0).sum())
                best = max(best, score)
        out.append(best)
    return out


class SharedBudgetTests(unittest.TestCase):
    def test_budget_cannot_be_reused_independently_for_two_ships(self):
        graph = csr_matrix(np.eye(3, dtype=bool))
        required = [set(), {0}, {1}]
        result = shared_curve(required, graph, 2)
        self.assertEqual(result["matched_by_shared_budget"], [1, 2, 3])
        self.assertEqual(result["matched_by_per_candidate_budget"], [1, 3, 3])

    def test_exact_for_parallel_ties_shared_dominators_and_ambiguous_matches(self):
        rng = np.random.default_rng(87)
        for _ in range(120):
            n, m = map(int, rng.integers(1, 8, size=2))
            edges = csr_matrix(rng.random((n, m)) >= .5)
            required = [set(np.flatnonzero(rng.random(6) >= .6)) for _ in range(n)]
            self.assertEqual(shared_curve(required, edges, 3)["matched_by_shared_budget"],
                             brute(required, edges, 3))


if __name__ == "__main__":
    unittest.main()
