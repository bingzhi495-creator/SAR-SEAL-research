import unittest
import numpy as np
from study import wrong_frequency, matched_selection


class controlsTest(unittest.TestCase):
    def test_wrong_frequency_keeps_every_feature_except_cross_segment_overlap(self):
        phases=[]
        for _ in range(3):
            p=np.exp(2j*np.pi*np.arange(20)/20)
            chip=np.zeros((20,33),complex)
            chip[:,8:25]=p[:,None]
            phases.append(chip)
        signal=np.concatenate((np.zeros((2,33),complex),*phases,np.zeros((2,33),complex)))
        features=np.array([7.,1.,2.,3.,1.,1.,1.,5.,6.])
        changed=wrong_frequency(signal,features)
        np.testing.assert_array_equal(changed[[0,1,2,3,7,8]],features[[0,1,2,3,7,8]])
        self.assertTrue(np.all(changed[4:7]<.1))

    def test_equal_count_preserves_original_score_then_row_for_tied_margin(self):
        calls=np.array([[.9,1,1],[1.,2,2],[1.,1,3],[.8,0,0]])
        np.testing.assert_array_equal(matched_selection(calls,np.array([2.,2.,2.,1.]),2),[2,1])
