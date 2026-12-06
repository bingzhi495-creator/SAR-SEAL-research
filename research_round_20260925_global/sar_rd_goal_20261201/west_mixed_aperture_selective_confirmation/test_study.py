import unittest

import numpy as np

from study import percent, policy_scores


class PolicyTests(unittest.TestCase):
    def test_joint_veto_requires_both_scores_low(self):
        short=np.array([.01,.9,.01,np.nan])
        long=np.array([.02,.01,.99,np.nan])
        matched=policy_scores(short,long)
        actual=np.where(matched["both"]<.05)[0]
        np.testing.assert_array_equal(actual,[0])

    def test_right_continuous_empirical_rank_and_ties(self):
        np.testing.assert_allclose(percent(np.array([0.,.2,.4,.5]),np.array([.1,.2,.2,.5])),[0.,.75,.75,1.])


if __name__=="__main__":
    unittest.main()
