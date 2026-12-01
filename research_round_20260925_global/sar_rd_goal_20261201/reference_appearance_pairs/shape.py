"""Rotationally invariant geometry of diffuse or compact bright scatter on a metric grid."""
import numpy as np


def coordinates(step):
    axis = np.arange(-240,241,20) if step==20 else np.arange(-245,246,10)
    y,x = np.meshgrid(axis,axis,indexing="ij")
    return np.stack((x,y),axis=-1)


def descriptor(power, valid, xy, step, coverage=1.0):
    dist = np.linalg.norm(xy,axis=-1)
    core, ring = dist<=100, (dist>=140)&(dist<=220)
    if valid[core].sum()<coverage*core.sum():
        return dict(status="incomplete_core")
    if valid[ring].sum()<.9*ring.sum():
        return dict(status="incomplete_ring")
    core &= valid
    back = np.median(power[ring&valid])
    assert np.isfinite(back) and back>0 and np.isfinite(power[core]).all()
    w = np.maximum(power[core]/back-2,0)
    bright = w>0
    initial = dict(contrast=float(10*np.log10(np.quantile(power[core],.95)/back)),
                   diameter=float(2*step*np.sqrt(bright.sum()/np.pi)))
    if bright.sum()<3:
        return dict(status="fewer_than_three_bright_cells",**initial)
    coords, w = xy[core][bright], w[bright]
    w /= w.sum()
    if 1/np.dot(w,w)<3:
        return dict(status="under_three_effective_bright_cells",**initial)
    displacement = coords-np.sum(coords*w[:,None],axis=0)
    cov = (displacement*w[:,None]).T @ displacement + np.eye(2)*step**2/12
    eigen = np.linalg.eigvalsh(cov)
    anisotropy = (eigen[1]-eigen[0])/eigen.sum()
    inner = np.sum(w[np.sum(displacement**2,axis=1)<=40**2])
    return dict(status="measured",anisotropy=float(anisotropy),radial40=float(inner),**initial)
