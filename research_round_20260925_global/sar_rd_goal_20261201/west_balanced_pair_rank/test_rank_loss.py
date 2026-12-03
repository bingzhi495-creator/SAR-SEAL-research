import unittest

import numpy as np
from scipy.optimize import check_grad

from rank_loss import coupling, loss


class CouplingChecks(unittest.TestCase):
    def test_low_cost_pairs_preferred_without_changing_weights_per_vessel(self):
        hazards=np.array([[0.,5.],[2.,0.],[3.,.3]])
        q=coupling(hazards)
        np.testing.assert_allclose(q.sum(axis=1),np.full(3,1/3),atol=1e-10)
        np.testing.assert_allclose(q.sum(axis=0),[.5,.5],atol=1e-10)
        self.assertGreater(q[0,0],q[0,1])
        self.assertGreater(q[2,1],q[2,0])

    def test_band_cost_changes_joint_but_not_marginal_weights(self):
        uniform=coupling(np.zeros((2,3)))
        concentrated=coupling(np.array([[0.,3.,5.],[5.,3.,0.]]))
        np.testing.assert_allclose(concentrated.sum(axis=0),uniform.sum(axis=0),atol=1e-10)
        np.testing.assert_allclose(concentrated.sum(axis=1),uniform.sum(axis=1),atol=1e-10)
        self.assertGreater(np.max(concentrated),np.max(uniform))

    def test_finite_difference_of_both_point_and_rank_objectives(self):
        x=np.array([[1.,-.2],[1.,.4],[1.,1.],[1.,-.5]])
        raw=np.array([-1.,.6,-.4,1.1])
        role=np.array([1.,-1.,1.,-1.])
        edges=(np.array([0,2]),np.array([1,3]),np.full((2,2),.25))
        def evaluate(v):
            return loss(v,x,raw,role,[edges])
        self.assertLess(check_grad(lambda v:evaluate(v)[0],lambda v:evaluate(v)[1],np.array([.1,-.4])),1e-6)


if __name__=="__main__":
    unittest.main()

