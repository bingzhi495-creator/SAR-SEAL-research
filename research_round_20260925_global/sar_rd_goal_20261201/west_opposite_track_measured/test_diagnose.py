"""Checks for supported, aligned repeat scattering and reference-independent masks."""
import numpy as np
from diagnose import measure, opposite_coverage, sampling_offsets


def main():
    x=sampling_offsets()
    q=len(x)
    views=np.zeros((5,3,q),float)
    site=np.flatnonzero(np.all(x==[120.,0.],axis=1))[0]
    views[:,0,site]=16.
    views[:,1,site]=16.
    views[3:,1,:]=np.nan
    views[1:,2,site]=16.
    ready,v=measure(views)
    np.testing.assert_array_equal(ready,[True,False,True])
    assert v["opposite"][0,0]==16 and v["opposite"][0,1]==1
    assert v["opposite_rotated"][0,0]==0
    assert v["cross"][0,0]==16 and v["cross_rotated"][0,0]==0
    assert np.isnan(v["cross"][1]).all()
    assert v["opposite"][2,1]==1. # The relative current gate can pass a flat, fully observed disk.
    np.testing.assert_array_equal(opposite_coverage(np.concatenate((views[:1],views[3:]))),[True,False,True])
    print("Repeated same-position, offset rotation and missing-look controls passed")


if __name__=="__main__":
    main()
