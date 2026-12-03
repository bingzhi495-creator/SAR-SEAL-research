"""Check score invariances and per-track validity in the short CFAR readout."""
import unittest

import numpy as np

from ragged import CORE, contrast, read_side_tracks


class Background(unittest.TestCase):
    def test_same_gain_for_both_sets_does_not_change_scores(self):
        rng=np.random.default_rng(1221)
        core=rng.normal(size=(3,64,17))+1j*rng.normal(size=(3,64,17))
        side=rng.normal(size=(3,64,8))+1j*rng.normal(size=(3,64,8))
        np.testing.assert_allclose(contrast(3*core,3*side),contrast(core,side),atol=1e-12)

    def test_invalid_side_columns_do_not_enter_spectrum(self):
        class Geometry:
            def valid(self,t,x):
                return (x>=0)&(x<512)&(x!=45)
        raw=np.ones((64,512),dtype=np.complex64)
        raw[:,55]=np.nan
        t=np.arange(64)[None]
        middle=np.array([30])
        candidates=np.array([[-1,5,45,55,80]])
        measured,n=read_side_tracks(raw,Geometry(),t,middle,candidates)
        control=contrast(raw[:,middle[0]+CORE][None],raw[:,[5,80]][None])
        self.assertEqual(n[0],8)
        np.testing.assert_allclose(measured,control)


if __name__=="__main__":
    unittest.main()

