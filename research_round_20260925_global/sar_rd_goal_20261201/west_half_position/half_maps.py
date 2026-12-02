"""Disjoint half-aperture power and blind transfer to a held-out local map."""
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path.insert(0,str(PUBLIC/"echo_spatial_shape"))
from patches import POINTS,RING,base,patches,phase

INNER=np.flatnonzero((np.abs(POINTS)<=2).all(axis=1))
POSITIONS=POINTS[INNER]
INDEX={tuple(rc):i for i,rc in enumerate(POSITIONS)}
TURN=np.array([INDEX[(-int(c),int(r))] for r,c in POSITIONS])
OPPOSITE=np.array([INDEX[(-int(r),-int(c))] for r,c in POSITIONS])


def halves(samples,cycles):
    weights=np.hanning(128)
    scaling=np.dot(weights,weights)
    result=[]
    for lower,upper in ((0,128),(128,256)):
        t=samples[:,lower:upper]
        ph=np.exp(-2j*np.pi*cycles[:,lower:upper])
        result.extend(np.abs(a@weights)**2/scaling for a in (t*ph,t*ph.conj()))
    return np.column_stack(result)


def render(raw,coordinates,parameters,radar,local):
    other=[]
    differences=[]

    def observe(samples,cycles):
        q=halves(samples,cycles)
        for index,(lo,hi,sign) in enumerate(((0,128,1),(0,128,-1),(128,256,1),(128,256,-1))):
            proof=local.scalar_energy(samples[0,lo:hi],sign*cycles[0,lo:hi])
            differences.append(abs(q[0,index]-proof)/max(proof,1e-24))
        other.append(q)

    older,error=phase.strength(raw,coordinates,parameters,radar,local,observe=observe)
    return np.column_stack((older,other[0])),max(error,*differences)


def response_map(power):
    assert (power>=0).all()
    bg=np.median(power[:,:,RING],axis=2,keepdims=True)
    assert (bg>0).all()
    return (10*np.log10(np.maximum(power[:,:,INNER]/bg,1e-20))).mean(axis=1)


def transfer(a,b,reindex=None):
    i=np.argmax(a,axis=1)
    j=np.argmax(b,axis=1)
    r=np.arange(len(a))
    peak=np.column_stack((a[r,i],b[r,j]))
    to_a,to_b=(reindex[j],reindex[i]) if reindex is not None else (j,i)
    selected=[a[r,to_a],b[r,to_b]]
    ranks=[]
    for field,score in zip((a,b),selected):
        position=score[:,None]
        ranks.append(((field<position).sum(1)+.5*(field==position).sum(1))/field.shape[1])
    compare=np.column_stack((np.mean(ranks,axis=0),(np.column_stack(selected)-peak).mean(1)))
    return compare,peak,i,j


def summarize(values):
    a,b=response_map(values[:,:,:,4]),response_map(values[:,:,:,6])
    c,d=response_map(values[:,:,:,5]),response_map(values[:,:,:,7])
    actual,peak,i,j=transfer(a,b)
    rotated,*_=transfer(a,b,TURN)
    opposite,*_=transfer(a,b,OPPOSITE)
    reverse,*_=transfer(c,d)
    return np.column_stack((peak.mean(1),peak.min(1),actual,rotated,opposite,reverse,POSITIONS[i],POSITIONS[j]))
