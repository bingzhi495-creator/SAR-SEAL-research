"""Measure same-location dual-channel structure on real, local coherent responses."""
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path.insert(0,str(PUBLIC/"echo_spatial_shape"))
from patches import POINTS,R2,CORE,RING,base,patches,phase

WATER=R2<=9
INNER=POINTS[WATER]
RADII=R2[WATER]
BY_POS={tuple(x):i for i,x in enumerate(INNER)}
OPPOSITE=np.array([BY_POS[tuple(-rc)] for rc in INNER])


def residual(fields):
    t=fields.copy()
    for rad in np.unique(RADII):
        pick=RADII==rad
        t[:,:,pick]-=t[:,:,pick].mean(axis=2,keepdims=True)
    return t


def top_weights(values, limit):
    border=np.partition(values,values.shape[1]-limit,axis=1)[:,-limit:]
    cutoff=border[:,:1]
    high=values>cutoff
    equal=values==cutoff
    return high+equal*(limit-high.sum(1,keepdims=True))/equal.sum(1,keepdims=True)


def cross_percentile(selector, held):
    all_matches=selector==selector.max(1,keepdims=True)
    compare=held[:,:,None]-held[:,None,:]
    rank=((compare>0).sum(2)+.5*(compare==0).sum(2))/held.shape[1]
    return (all_matches*rank).sum(1)/all_matches.sum(1)


def overlap(a,b):
    normal=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    corr=np.divide((a*b).sum(1),normal,out=np.zeros(len(a)),where=normal>1e-12)
    ranked=np.minimum(top_weights(a,5),top_weights(b,5)).sum(1)/5
    quality=.5*(cross_percentile(a,b)+cross_percentile(b,a))
    return np.column_stack((corr,ranked,quality))


def shuffle(field):
    rng=np.random.default_rng(54217)
    output=field.copy()
    for r in np.unique(RADII):
        idx=np.flatnonzero(RADII==r)
        order=np.argsort(rng.random((len(field),len(idx))),axis=1)
        output[:,idx]=np.take_along_axis(field[:,idx],order,axis=1)
    return output


def summarize(q):
    true=q[:,:,:,1]
    incoherent=q[:,:,:,3]
    contrast=10*np.log10(true[:,:,CORE].max(2)/np.median(true[:,:,RING],axis=2))
    real=residual(10*np.log10(true[:,:,WATER]))
    other=residual(10*np.log10(incoherent[:,:,WATER]))
    vv,vh=real[:,0],real[:,1]
    return np.column_stack((contrast[:,1]-contrast[:,0],overlap(vv,vh),
                            overlap(vv,vh[:,OPPOSITE]),overlap(vv,shuffle(vh)),
                            overlap(other[:,0],other[:,1])))
