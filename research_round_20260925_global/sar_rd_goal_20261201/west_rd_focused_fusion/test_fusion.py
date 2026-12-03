"""Tests for stable union, co-located duplicate suppression and grouped placebo."""
import unittest
import numpy as np

from fusion import merge, candidate_features, suppress


class FusionTest(unittest.TestCase):
    def test_pair_and_disconnected_focused_reserve(self):
        rd = np.array([[-1.2, 0, 0],[-1.,0,30]])
        focused = np.array([[-0.9,0,5],[-1.,40,40]])
        g = merge(rd,focused,"20200719")
        self.assertEqual(g.pairs_before_suppression,1)
        self.assertEqual(len(g.rows),3)
        np.testing.assert_array_equal(g.rows[g.paired,1:],[[0,5]])
        self.assertEqual(len({tuple(x) for x in g.rows[:,1:]}),3)

    def test_suppression_tie_keeps_stable_representative(self):
        x = np.array([[0.,0.],[0.,10.],[20.,0.]])
        order = suppress(x,np.ones(3))
        np.testing.assert_array_equal(order,[0,2])

    def test_paired_controls_keep_common_slots(self):
        rd=np.array([[-1.,0,0],[-1.,0,30],[-1.,0,60]])
        f=np.array([[-.5,0,1],[-.4,0,32],[-.2,0,62]])
        p=merge(rd,f,"20200724")
        a=candidate_features(p,"partner")
        b=candidate_features(p,"shuffled")
        z=candidate_features(p,"anchor")
        np.testing.assert_array_equal(a[:,:5],b[:,:5])
        np.testing.assert_array_equal(a[:,:5],z[:,:5])
        np.testing.assert_array_equal(np.sort(a[:,5:],axis=0),np.sort(b[:,5:],axis=0))
        np.testing.assert_array_equal(z[:,5:],np.zeros((len(z),2)))


if __name__ == "__main__":
    unittest.main()