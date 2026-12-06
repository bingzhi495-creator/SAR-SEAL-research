"""Check local-contrast shapes, controls, and missing-support handling."""
import unittest

import numpy as np

import study


class RidgeTests(unittest.TestCase):
    def test_measured_tone_and_rescaling(self):
        cfar=study.load("west_joshi_rd_cfar_baseline/cfar.py")
        generator=np.random.default_rng(71)
        size=(3,128,97)
        traces=generator.standard_normal(size)+1j*generator.standard_normal(size)
        tone=np.exp(2j*np.pi*np.arange(128)*23/128)[None,:,None]
        traces[:,:,47:50]+=18*tone
        shape=study.half_contrast(cfar,traces)
        self.assertEqual(shape.shape,(3,4))
        self.assertTrue(np.isfinite(shape).all())
        self.assertTrue((shape[:,:3]>10).all())
        np.testing.assert_allclose(shape,study.half_contrast(cfar,traces*np.array([2,3,.1])[:,None,None]),atol=1e-10)
        contaminated=traces.copy()
        contaminated[:,:,cfar.REF]+=2*tone
        shifted=study.half_contrast(cfar,contaminated)
        self.assertTrue((shifted[:,3]>shape[:,3]+5).all())

    def test_guard_preserves_missing_and_threshold_ties(self):
        values=np.array([[2,1,1,1],[1,2,2,2],[np.nan,0,0,0]])
        np.testing.assert_array_equal(study.included(values,0,2),[True,False,True])
        np.testing.assert_array_equal(study.included(values,None,None),[True,True,True])


if __name__=="__main__":
    unittest.main()
