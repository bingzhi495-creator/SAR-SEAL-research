"""Check that support-aware readouts never introduce fake side-rail values."""
import unittest
import numpy as np

from experiment import side_contrast, conditional_ranks, mix, NAMES


class SupportTest(unittest.TestCase):
    def test_partial_and_matched_directions(self):
        db = np.array([[1., 3., 2., 4.], [1., 200., np.nan, 4.], [1., 2., np.nan, np.nan]])
        support = np.array([[True,True,True,True], [True,False,False,True], [True,True,False,False]])
        good, contrast = side_contrast(np.array([6.,6.,6.]), db, support)
        np.testing.assert_array_equal(good, [True,True,False])
        np.testing.assert_array_equal(contrast[good], [3.,2.])
        self.assertTrue(np.isnan(contrast[-1]))

    def test_conditional_ranking_does_not_reward_small_support(self):
        a = np.array([1.,50.,30.,10.,np.nan])
        masks = np.array([[1,1,1,1],[1,1,1,1],[1,0,0,1],[0,1,1,0],[1,1,0,0]], dtype=bool)
        out = conditional_ranks(a,masks)
        np.testing.assert_array_equal(out[:4], [0.,1.,.5,.5])
        self.assertTrue(np.isnan(out[-1]))

    def test_all_candidates_get_finite_scores(self):
        center = np.array([0.,1.,.8])
        geometry = np.array([1.,np.nan,.2])
        out = mix(center, geometry)
        np.testing.assert_allclose(out,np.array([.25,1.,.65]))
        self.assertEqual(len(NAMES),7)


if __name__ == "__main__":
    unittest.main()


