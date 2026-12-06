import unittest
from types import SimpleNamespace

import numpy as np

from study import alternatives, best_possible, matched_replacements, pick_replacements


class ReassignmentTests(unittest.TestCase):
    def test_equal_search_zone_and_outward_direction(self):
        xyz = np.array([[100., 0., 0.], [450., 0., 0.], [100., 300., 0.],
                        [-200., 0., 0.], [140., 0., 0.]])
        vals = np.column_stack(([-1., -1.4, -1.3, -1.2, -1.1], np.zeros((5, 2))))
        daily = SimpleNamespace(points=xyz, rows=vals, eligible=np.array([False, True, True, True, True]),
                                nearest=np.zeros(5, dtype=int), sites=np.array([[0., 0., 0.]]))
        a, b = alternatives(daily, 0)
        np.testing.assert_array_equal(a, [1])
        np.testing.assert_array_equal(b, [2])

    def test_budget_is_one_per_site_and_candidate(self):
        bank = [(0, 1, np.array([101, 102]), np.array([109])),
                (2, 1, np.array([107]), np.array([108])),
                (3, 2, np.array([101]), np.array([105]))]
        self.assertEqual(matched_replacements(bank), ([(0, 101)], [(0, 109)]))
        self.assertEqual(pick_replacements(bank), [(0, 101)])

    def test_geometry_capacity_handles_candidate_competition(self):
        graph = SimpleNamespace(ship_ids={10, 11, 12}, neighbors=[([10], 'tp'),
                                ([11, 12], 'tp'), ([10], 'tp')])
        one = [(99, 1, [1, 2], [])]
        two = [*one, (98, 2, [1], [])]
        self.assertEqual(best_possible(graph, [0], one)['with_outward_maximum'], 2)
        self.assertEqual(best_possible(graph, [0], two)['with_outward_maximum'], 2)


if __name__ == '__main__':
    unittest.main()
