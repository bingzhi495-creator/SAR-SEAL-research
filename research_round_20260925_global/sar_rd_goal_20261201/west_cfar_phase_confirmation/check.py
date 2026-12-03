"""Confirm a zero correction conserves base ordering and fit uses only admitted rows."""
import numpy as np

from fusion_rules import fit_scales, score_column, FEATURES


def run():
    classic = np.array([[0., 1., 10., 5., 4.], [0., 9., 50., 12., 1.],
                        [0., 3., 11., 7., 2.], [0., 99., 1e5, 71., 1.]])
    phase = np.array([[1., 12., -3., 5.], [4., 7., 5., 1.], [0., 3., 6., 4.],
                      [np.nan, np.nan, np.nan, np.nan]])
    norm = fit_scales(classic, phase)
    for name, index in (("os",1),("k_uncensored",2),("joshi_k",3)):
        one = score_column(classic,phase,name,FEATURES[0],0.,norm)
        np.testing.assert_array_equal(np.argsort(one[:3]),np.argsort(classic[:3,index]))
        assert np.isnan(one[-1])
    base = score_column(classic,phase,"os","phase256",0.,norm)
    added = score_column(classic,phase,"os","phase256",.5,norm)
    assert np.max(abs(added[:3]-base[:3]))<.5 and (added[:3]!=base[:3]).any()
    q = fit_scales(classic[:3],phase[:3])
    assert q==norm
    print("Positive monotone CFAR normalization, bounded residual and missing-support exclusion passed")


if __name__=="__main__":
    run()

