"""Boundary-adjusted low-confidence alternatives. Same maximum of six per retained primary."""
from pathlib import Path
import sys
from contextlib import contextmanager
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import ranking
from ranking import h
import cv2

def restored(i,b,kind):
    """Crop-space implementation of refined.build for a single requested threshold."""
    x,y,w=h.geo[i]
    ax=max(0,int(x)-2);ay=max(0,int(y)-2)
    size=(min(800,int(x+w)+3)-ax,min(800,int(y+w)+3)-ay)
    if min(size)<=0:return {}
    lo=(ax,ay)
    p,v=h.fields[i].astype('f')
    area=h.d.paint(h.geo[i],p,-.5,-.5,lo,size)
    raw=h.d.paint(h.geo[i],v,0,0,lo,size)
    pos=area>.5
    sure=float(area[pos].sum()/max(1.,pos.sum()+area[~pos].sum()))
    side=max(b[2]-b[0],b[3]-b[1])
    def place(z,val):
        t=z.copy()
        a,b=h.orig[i]
        l,k,r,u=max(ax,a),max(ay,b),min(ax+size[0],a+128),min(ay+size[1],b+128)
        if r>l and u>k:t[k-ay:u-ay,l-ax:r-ax]=val[k-b:u-b,l-a:r-a]
        return t
    if 4<=side<=108:
        blend=.35*area+.65*place(area,h.native[i,0])
        vv=(1-.7)*raw+.7*place(raw,h.native[i,1])
        poly=h.d.contour(vv>.5)/np.float32(3.)+np.float32(2/3)*h.d.contour(vv>.42)
        main=.55*blend+(1.-.55)*poly
        cutoff=.42 if kind.startswith('adapt') and side<20 else .52
    else:
        blend=area
        main=.4*area+.2*h.d.contour(raw>.5)+.4*h.d.contour(raw>.42)
        cutoff=.5
    def encode(t,threshold):return h.d.encode(t>threshold,ax,ay)
    rle=encode(main,cutoff)
    if not rle:return {}
    q=h.quality[i]
    score=float(min(1.,b[4]**.72*float(q[0])**.5*float(q[1:].mean())**.15*sure**2))
    extra=[]
    if b[4]*sure>=.035:
        corr=kind.endswith(('corr','diagonal'))
        field=blend if corr else area
        extra=[(encode(field,.15 if corr else .2),.05),(encode(field,.85 if corr else .82),.05)]
        offsets=((-1,-1),(-1,0),(0,-1),(0,0)) if kind.endswith('diagonal') else ((-.5,0),(-.5,-1),(0,-.5),(-1,-.5))
        for dx,dy in offsets:extra.append((encode(h.d.paint(h.geo[i],p,dx,dy,lo,size),.5),.014))
    return {'main_quality':(score,rle,extra)}

KINDS=('fixed','adapt','fixed_corr','adapt_corr','fixed_diagonal','adapt_diagonal')
@contextmanager
def use(kind):
    original=h.build
    assert kind in KINDS
    try:
        h.build=lambda i,b: restored(i,b,kind)
        yield
    finally:h.build=original

def sample(iid,boxes,probs,start,kind):
    with use(kind):
        return ranking.generate(iid,boxes,probs,start,['plain'])['plain']
