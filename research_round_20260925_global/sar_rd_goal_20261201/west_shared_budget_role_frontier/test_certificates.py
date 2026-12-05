from unittest import TestCase

import numpy as np
from scipy.sparse import csr_matrix

from certificates import SharedBudget


class ExactRoleBudgets(TestCase):
    def test_cost_counts_shared_alerts_once_and_respects_real_ship_cardinality(self):
        g = csr_matrix([[1, 0], [1, 0], [0, 1], [0, 1]])
        premise = SharedBudget([{0, 2}, {1}, {0, 2}, {1, 3}], g,
                               np.array(["explicit_nonship"] * 2 + ["unmatched"] * 2),
                               np.array(["a", "b", "a", "b"]), target=2, limit=4)
        result = premise.solve()
        self.assertEqual(result["record"]["total"], 2)
        self.assertEqual(result["record"]["known"], 1)
        self.assertEqual(result["record"]["unmatched"], 1)
        self.assertTrue(result["record"]["certified"])
        self.assertEqual(premise.solve(cap_known=0)["record"]["outcome"], "infeasible")
        self.assertEqual(premise.solve(cap_total=2, excluded={0})["record"]["total"], 2)

    def test_one_day_exemption_retains_every_charge_in_other_day(self):
        g = csr_matrix([[1, 0], [0, 1]])
        premise = SharedBudget([{0, 1}, {2, 3}], g, np.array(["explicit_nonship"] + ["unmatched"] * 3),
                               np.array(["a", "a", "b", "b"]), target=2, limit=4)
        self.assertEqual(premise.exemption(2, None)["minimum_exempted"], 2)
        self.assertEqual(premise.exemption(2, "b")["minimum_exempted"], 2)
        self.assertEqual(premise.exemption(2, "a")["outcome"], "infeasible")
        self.assertEqual(premise.solve(cap_total=4, excluded={1})["record"]["outcome"], "infeasible")
