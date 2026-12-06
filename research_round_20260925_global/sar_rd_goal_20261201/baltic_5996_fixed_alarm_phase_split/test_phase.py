from unittest import TestCase
import numpy as np
from study import half_metrics

class PhaseTest(TestCase):
    def test_consistent_reversed_and_unbalanced(self):
        balance, coherent = half_metrics(np.array([1+0j,1+0j,1+0j]), np.array([1+0j,-1+0j,.25+0j]))
        np.testing.assert_allclose(balance,[1,1,.25])
        np.testing.assert_allclose(coherent,[1,0,1])
