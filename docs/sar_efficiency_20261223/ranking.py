"""Mask quality evidence and deterministic post-processing for single or dual scale detectors."""
from pathlib import Path
import sys
import numpy as np
from pycocotools import mask
from scipy.special import expit
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'sar_rebuild_20261223'),str(HERE.parent/'sar_design_20261222')]
import refined as h
from fast_masks import compact_rle

GEOM=('plain','adaptive')
h.NEW['tiny']=('main',.42,.72,.5,.15,2.,2)
h.NEW['mid']=('main',.52,.72,.5,.15,2.,2)

def logit(x):
    x=np.clip(x,.0001,.9999)
    return np.log(x/(1-x))

def features(box,q,p,mask_rle,extras,s):
    # Evidence available at inference. All auxiliary shapes use unmodified outputs.
    area=float(mask.area(mask_rle))
    x,y,w,d=mask.toBbox(mask_rle)
    a=np.log(np.sqrt(area)/24)
    z=abs(np.log(w/d))
    u,v,r,b,c=box
    x1=max(x,u);x2=min(x+w,r);y1=max(y,v);y2=min(y+d,b)
    inter=max(0,x2-x1)*max(0,y2-y1)
    ov=inter/((r-u)*(b-v)+w*d-inter)
    sc=logit(s)
    f=[1.,sc,a,max(a,0.),z,a*sc,z*sc]
    # Split detector support, query confidence, ordinal mask quality and raster certainty.
    sure=(s/(c**(.72*.4)*max(.001,float(p))**(.72*.6)*max(1e-8,float(q[0]))**.5*
        max(1e-8,float(q[1:].mean()))**.15))**.5
    f+= [logit(c),logit(p),logit(sure),logit(q[0]),logit(q[1:].mean()),float(q[1:5].mean()),
          float(q[5:9].mean()),float(q[9:].mean()),sc*sc/5]
    # Boundary stability under dilation, contraction and sub-pixel translations.
    m=[e for e,rate in extras]
    ious=np.zeros(6)
    if m:
        keep=[k for k,rle in enumerate(m) if rle]
        if keep:ious[keep]=mask.iou([mask_rle],[m[k] for k in keep],[0]*len(keep))[0]
    f+=[ov,area/(w*d),min(4.,area/((r-u)*(b-v))),float(min(x,y,800-x-w,800-y-d)<1),
        *ious[:2],np.mean(ious[2:]),np.min(ious[2:]),abs(ious[2]+ious[3]-ious[4]-ious[5]),
        abs(ious[2]-ious[3])+abs(ious[4]-ious[5])]
    return f

def generate(iid,boxes,probs,start,geometries):
    """NMS uses the same query score for every experiment. No GT or stored predictions."""
    h.arms=['main_quality']+(['tiny','mid'] if 'adaptive' in geometries else [])
    raw=[]
    with compact_rle():
        for i,box in enumerate(boxes,start):raw.append(h.build(i,box))
    outs={}
    for geom in geometries:
        scored=[]
        for i,(b,d) in enumerate(zip(boxes,raw),start):
            side=max(b[2]-b[0],b[3]-b[1])
            key=('tiny' if side<20 else 'mid') if geom=='adaptive' and 4<=side<=108 else 'main_quality'
            if key not in d:continue
            s,rle,extra=d[key]
            s=min(1.,s*(max(.001,float(probs[i]))/b[4])**(.72*.60))
            scored.append((s,i,rle,extra))
        keep=[];main=[];rest=[]
        for s,i,m,ex in sorted(scored,key=lambda t:-t[0]):
            if keep and mask.iou([m],keep,[0]*len(keep)).max()>.60:continue
            keep.append(m)
            f=features(boxes[i-start],h.quality[i],probs[i],m,ex,s)
            main.append((s,m,f,1.))
            seen={m['counts']}
            for r,rate in ex:
                if r and r['counts'] not in seen:rest.append((s*rate,r,f,rate));seen.add(r['counts'])
            if len(keep)==100:break
        order=sorted(main+rest,key=lambda t:-t[0])[:100]
        doc=dict(image_id=iid,coco=[dict(image_id=iid,category_id=1,score=s,segmentation=m) for s,m,f,k in order])
        x=np.asarray([f+[k] for s,m,f,k in order],float).reshape(-1,27)
        outs[geom]=(doc,x)
    return outs

def predict(x,params):
    n=params['features']
    q=np.clip((x[:,:n]-params['center'])/params['scale'],-5,5)
    p=expit(q@np.asarray(params['coeff']).T)
    scores=p.mean(1)
    # Backups stay subordinate to their parent and keep the same score multipliers.
    return scores*x[:,-1]

def rescore(doc,scores):
    r=[dict(v,score=float(s)) for v,s in zip(doc['coco'],scores)]
    assert len(r)==len(doc['coco'])
    return dict(image_id=doc['image_id'],coco=sorted(r,key=lambda v:-v['score']))
