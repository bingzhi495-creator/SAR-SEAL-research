import unittest

import numpy as np

from review import order_calls, take_attempts, score_reviewed


class ReviewTests(unittest.TestCase):
    def test_review_budget_uses_physical_row_column_to_break_score_ties(self):
        a = np.array([[2.,1,2],[2.,2,1],[2.,1,1],[1.,0,0],[3.,6,7]])
        np.testing.assert_array_equal(order_calls(a), [4,2,0,1,3])
        self.assertEqual(take_attempts(7, (1,2)), 4)

    def test_missing_rejected_even_if_high_score_and_only_reviewed_pass(self):
        rows = np.array([[3.,10,10],[2.,20,20],[1.,30,30]])
        ready = np.array([False,True,True])
        out = score_reviewed(rows, ready, np.array([0.,.2,.95]), 2, .5)
        np.testing.assert_allclose(out,np.array([[1.9,20,20]]))
