import unittest
import numpy as np
from scipy.sparse import csr_matrix
from solver import solve


class TestClosure(unittest.TestCase):
    def test_two_equal_report_rows_have_one_duplicate(self):
        graph = csr_matrix([[1], [1]], dtype=bool)
        found = solve([{0, 1}, {0, 1}], [set(), set()], graph, target=1, limit=3)
        self.assertEqual(found["certified_minimum"], 1)
        self.assertEqual(found["duplicates"], 1)
        self.assertEqual(found["matched"], 1)

    def test_using_extra_ship_avoids_fake_duplicate(self):
        graph = csr_matrix([[1, 0], [0, 1]], dtype=bool)
        found = solve([{0, 1}, {0, 1}], [{0}, {0}], graph, target=1, limit=3)
        self.assertEqual(found["certified_minimum"], 1)
        self.assertEqual(found["duplicates"], 0)
        self.assertEqual(found["matched"], 2)

    def test_dated_test_scope_with_insufficient_budget(self):
        graph = csr_matrix([[1], [1]], dtype=bool)
        found = solve([{0, 1}, {0, 1}], [{0}, {0}], graph, target=1, limit=1)
        self.assertTrue(found["certified_infeasible"])

    def test_exact_cost_against_all_finite_rule_sets(self):
        from solver import positive_closure
        from scipy.sparse.csgraph import maximum_bipartite_matching

        rng = np.random.default_rng(10715)
        for _ in range(12):
            observed = rng.integers(0,3,size=(6,2))
            roles = [("shared" if i<4 else "separate",) for i in range(6)]
            requirements = positive_closure(observed,roles,np.arange(6))
            expect = [{j for j in range(6) if roles[i]==roles[j] and np.all(observed[j]>=observed[i])}
                      for i in range(6)]
            self.assertEqual(requirements,expect)
            edges = csr_matrix(rng.uniform(size=(6,4))>.64)
            charges = [set(np.flatnonzero(rng.uniform(size=4)>.62)) for _ in range(6)]
            best = None
            for mask in range(64):
                chosen = {i for i in range(6) if mask & (1<<i)}
                if any(not requirements[i]<=chosen for i in chosen):
                    continue
                matching = np.count_nonzero(maximum_bipartite_matching(edges[sorted(chosen)],
                                                                      perm_type="column")>=0)
                if matching<3:
                    continue
                cost = len(set().union(*(charges[i] for i in chosen))) + len(chosen)-matching
                best = cost if best is None else min(best,cost)
            actual = solve(requirements,charges,edges,target=3,limit=8)
            if best is None:
                self.assertTrue(actual["certified_infeasible"])
            else:
                self.assertEqual(actual["certified_minimum"],best)

    def test_greedy_order_loses_opportunity_that_matching_keeps(self):
        from solver import solve

        graph = csr_matrix([[1, 1], [1, 0], [0, 0]], dtype=bool)
        closure = [{0, 1}, {0, 1}, {2}]
        charges = [set(), set(), set()]
        best = solve(closure,charges,graph,target=2,limit=3)
        self.assertEqual(best["certified_minimum"],0)
        blocked = solve(closure,charges,graph,target=2,limit=3,
                        ordered_preferences=([0,1,2], [[0,1],[0],[]]))
        self.assertTrue(blocked["certified_infeasible"])
        recovered = solve(closure,charges,graph,target=2,limit=3,
                          ordered_preferences=([1,0,2], [[0,1],[0],[]]))
        self.assertEqual(recovered["certified_minimum"],0)

    def test_fixed_greedy_integer_constraints_against_exhaustive_subsets(self):
        rng = np.random.default_rng(100291)
        for _ in range(10):
            raw_graph = rng.uniform(size=(6,4))>.59
            edges = csr_matrix(raw_graph)
            order = rng.permutation(6).tolist()
            preferences = [rng.permutation(np.flatnonzero(row)).tolist() for row in raw_graph]
            levels = rng.integers(0,4,size=6)
            required = [{j for j in range(6) if levels[j]>=level} for level in levels]
            charges = [{level} for level in levels]
            optimum = None
            for mask in range(64):
                keep = {i for i in range(6) if mask & (1<<i)}
                if any(not required[i]<=keep for i in keep):
                    continue
                spent = set()
                for i in order:
                    if i in keep:
                        found = next((ref for ref in preferences[i] if ref not in spent),None)
                        if found is not None:
                            spent.add(found)
                if len(spent)>=3:
                    cost = len(set().union(*(charges[i] for i in keep))) + len(keep)-len(spent)
                    optimum = cost if optimum is None else min(optimum,cost)
            checked = solve(required,charges,edges,target=3,limit=8,
                            ordered_preferences=(order,preferences))
            if optimum is None:
                self.assertTrue(checked["certified_infeasible"])
            else:
                self.assertEqual(checked["certified_minimum"],optimum)
