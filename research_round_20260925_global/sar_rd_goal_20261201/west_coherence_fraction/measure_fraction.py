"""Same-sample coherent fractions and equal-support control inputs."""
import numpy as np

N=256
CORE=5


def local(values):
    return np.median(values[:,:,:CORE],axis=2)-np.median(values[:,:,CORE:],axis=2)


def both(d):
    return np.column_stack((d.mean(1),d[:,1]-d[:,0]))


def shares(power):
    assert power.ndim==4 and power.shape[1:]==(2,13,4)
    denom=power[:,:,:,3]
    assert np.isfinite(power).all() and (denom>0).all()
    aligned=np.stack((power[:,:,:,1],power[:,:,:,2]),axis=3)
    ratio=aligned/(N*denom[:,:,:,None])
    assert (ratio>=0).all() and ratio.max(initial=0)<=1+1e-10
    names=[both(local(10*np.log10(np.maximum(ratio[:,:,:,i],1e-24)))) for i in (0,1)]
    names.append(both(local(10*np.log10(denom))))
    return np.stack(names,axis=1),float(ratio.max(initial=0))
