from types import SimpleNamespace
from unittest import TestCase, main
import numpy as np

from study import parent_sample


class RangeAdmissibilityTest(TestCase):
    def test_boundaries_and_invalid_parent_row_remain_invalid(self):
        g = SimpleNamespace(burst_row=1,first_sample=1,first_valid=np.array([1,-1,2]),
                            last_valid=np.array([4,-1,3]),focused=lambda times,ranges:(times,ranges))
        self.assertEqual(parent_sample(g,np.array([[0,1,2],[-1,2,3]]),np.array([[3],[1]])).tolist(),
                         [[True,False,True],[False,False,False]])


if __name__=="__main__":
    main()
