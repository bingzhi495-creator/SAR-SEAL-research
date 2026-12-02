"""Analytic checks for matched local references and the small objective."""
import unittest
import numpy as np

from peer import medians, paired_rows, objective


class TestPeer(unittest.TestCase):
    def test_ignore_self_and_high_score_mismatch(self):
        xy = np.array([[0,0],[0,250],[250,0],[0,500],[500,0]])
        z = np.array([0., 0., .1, -.1, 2.])
        x = np.array([[100.],[1.],[2.],[6.],[900.]])
        center, count = medians(xy, z, x, np.ones(len(z), dtype=bool))
        self.assertEqual(count[0], 3)
        self.assertEqual(center[0,0], 2.)
        self.assertEqual(count[-1], 0)

    def test_pairs_exactly_gate_distance_and_score(self):
        xy = np.array([[0,0], [250,0], [1600,0], [270,0]])
        a,b = paired_rows(xy, np.array([0., .8, .1, -2.]), np.array([1., -1., -1., -1.]), 1200.)
        np.testing.assert_array_equal(a,[0])
        np.testing.assert_array_equal(b,[1])

    def test_joint_gradient_matches_numerical(self):
        from scipy.optimize import check_grad
        x = np.array([[1., .6, 1.], [1., .4, .2], [1., -.1, -.2], [1.,-.4,-1.]])
        y = np.array([1.,1.,-1.,-1.])
        g = x[[0,1]] - x[[2,3]]
        def cost(w):
            return objective(w,x,y,g)
        err=check_grad(lambda w:cost(w)[0],lambda w:cost(w)[1],np.array([.3,-.2,.7]))
        self.assertLess(err, 2e-7)


if __name__ == "__main__":
    unittest.main()