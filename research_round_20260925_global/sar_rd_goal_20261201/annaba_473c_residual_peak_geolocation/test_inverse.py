import unittest
import numpy as np
from study import solve_xy

class PositionCheck(unittest.TestCase):
    def test_two_constraint_solver_roundtrips(self):
        matrix=np.array([[.5,.1],[.01,.08]])
        expected=np.array([500.,-45.])
        xy, fit=solve_xy(lambda offset: matrix@offset, matrix@expected, (1.,.1))
        np.testing.assert_allclose(xy,expected,atol=1e-7)
        np.testing.assert_allclose(fit,0,atol=1e-9)
