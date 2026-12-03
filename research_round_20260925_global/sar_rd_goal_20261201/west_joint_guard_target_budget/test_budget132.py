from itertools import combinations
import unittest

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from budget132 import MinimumBudget


class BudgetTest(unittest.TestCase):
    def test_shared_false_alert_and_unique_matching(self):
        graph = csr_matrix([[1,0,0], [1,0,0], [0,1,1], [0,1,0], [0,0,1]])
        mandatory = ({1,3}, {1,4}, {1,3}, {2,4}, {3})
        known = {1,2}
        problem = MinimumBudget(graph, mandatory, known)
        candidates = []
        for chosen in combinations(range(5), 3):
            if np.count_nonzero(maximum_bipartite_matching(graph[list(chosen)], perm_type="column") >= 0) < 3:
                continue
            items = set.union(*(mandatory[i] for i in chosen))
            candidates.append((len(items & known), len(items - known)))
        for charge, cap in (("confirmed", None), ("all", None), ("all", 1), ("unmatched", 1)):
            values = [x if charge == "confirmed" else y if charge == "unmatched" else x+y
                      for x,y in candidates if cap is None or x <= cap]
            result = problem.solve(3, charge, cap)
            self.assertEqual(result["exact"], min(values))
        self.assertEqual(problem.solve(4, "all")["status"], "infeasible")


if __name__ == "__main__":
    unittest.main()
