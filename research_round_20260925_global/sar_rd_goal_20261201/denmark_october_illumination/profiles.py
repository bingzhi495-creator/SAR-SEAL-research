"""Spatially held out response models for four temporal intensity samples."""
import numpy as np


def features(power, slant, time):
    assert power.shape[1] == 4 and len(time) == 4
    assert np.isfinite(power).all() and np.all(power > 0)
    smooth = power / power.sum(axis=1, keepdims=True)
    contrast = np.log(power[:,2:].mean(axis=1)/power[:,:2].mean(axis=1))
    moments = smooth @ time
    return np.column_stack((slant/10000., (slant/10000.)**2, np.log(power.mean(axis=1)), contrast, moments))


def swap_shapes(shape, slant, fold):
    out = shape.copy()
    key = np.column_stack((fold,np.floor(slant/5000.).astype(int)))
    for k in np.unique(key,axis=0):
        i = np.flatnonzero((key==k).all(axis=1))
        order = np.random.default_rng(np.random.SeedSequence([440891, *k])).permutation(i)
        out[order] = shape[np.roll(order,len(order)//2)]
    return out


def train_ridge(source,y,target):
    mean=source.mean(axis=0)
    scale=np.maximum(source.std(axis=0),1e-9)
    z=(source-mean)/scale
    bias=y.mean()
    gram=z.T@z + .05*len(y)*np.eye(z.shape[1])
    coef=np.linalg.solve(gram,z.T@(y-bias))
    return bias+((target-mean)/scale)@coef


def ridge_out_of_fold(features, y, groups):
    estimate = np.empty(len(y))
    for fold in np.unique(groups):
        use=groups!=fold
        estimate[~use]=train_ridge(features[use],y[use],features[~use])
    return estimate