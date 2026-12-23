"""View-aware instance selection and local probability voting. No additional network parameters."""
from pathlib import Path
import sys,argparse
import numpy as np
from pycocotools import mask
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from assess import read,save,digest,dataset,evaluate,predictions

def proposals(domain,profile):
    if domain=='ssdd':
        return [('smallcon','unit'),('smallcon','zoom'),('smallcon','unit','zoom')]
    return [('unit','zoom')]

def methods(domain,profile):
    result={}
    for post in ['raw','cal']:
        for seq in proposals(domain,profile):
            for kind in ['top','support','mean','shrink','extent']:
                k='_'.join([*seq,kind,post])
                result[k]=([v+'_'+post for v in seq],kind)
    return result

def confidence(rows,kinds):
    s=np.array([r['score'] for r in rows])
    if not len(rows):return s
    if kinds is None:return s
    side=mask.toBbox([r['segmentation'] for r in rows])[:,2:].max(1)
    # Reduce the influence of the upsampled branch when the long side is large.
    prior=np.clip((side-22.)/42,0,1)
    reliability=np.array([1-.38*t if a=='zoom' else .76+.24*t if a=='smallcon' else 1.
                          for t,a in zip(prior,kinds)])
    return s*reliability

def vote(rles,weights,t):
    boxes=mask.toBbox(rles).astype(int)
    x,y=boxes[:,:2].min(0);r,b=(boxes[:,:2]+boxes[:,2:]).max(0)
    img=mask.decode(rles)
    sub=img[y:b,x:r].astype(float)
    acc=np.sum(sub*weights,axis=2)
    binary=acc>=t
    if not binary.any():return rles[0]
    out=np.zeros(img.shape[:2],'u1',order='F');out[y:b,x:r]=binary
    v=mask.encode(out);v['counts']=v['counts'].decode('ascii')
    return v

def fuse(lists,keys,kind):
    # Treat low-confidence fallback shapes separately so they never cast a second vote.
    full=[r for d in lists for r in d]
    if not full:return []
    branch=np.repeat(np.arange(len(lists)),[len(d) for d in lists])
    masks=[r['segmentation'] for r in full]
    overlap=mask.iou(masks,masks,[0]*len(masks))
    sc=confidence(full,[keys[j].split('_')[0] for j in branch] if kind=='extent' else None)
    order=np.argsort(-sc,kind='stable')
    active=np.ones(len(full),bool);out=[];aux=[]
    for k in order:
        if not active[k]:continue
        same=overlap[k]>.52
        if sc[k]<.03 or kind=='top':
            out.append(dict(full[k],score=float(sc[k])))
            active[same]=False
        else:
            idx=[k]
            for j in range(len(lists)):
                if j==branch[k]:continue
                pool=np.flatnonzero(active & same & (branch==j) & (sc>=.03))
                if len(pool):idx.append(pool[np.argmax(sc[pool])])
            weights=sc[idx]**1.5;weights/=weights.sum()
            score=.76*sc[k]+.24*sc[idx].sum()/len(lists)
            rle=masks[k]
            if len(idx)>1 and kind in ('mean','shrink','extent'):
                # 0.56 selects the intersection when two votes have similar strength.
                rle=vote([masks[j] for j in idx],weights,.56 if kind=='shrink' else .50)
            out.append(dict(full[k],score=float(score),segmentation=rle))
            active[same]=False
        active[k]=False
        if len(out)>=100:break
    return sorted(out,key=lambda r:-r['score'])[:100]

def dev(a):
    root=a.local/('dev_'+a.domain+'_'+a.profile)
    db,pin=dataset(a.local,a.domain,'dev')
    data={k:d for k,_,d in predictions(root,db)}
    singles=read(HERE/'results'/(root.name+'.json'))
    assert singles['record']==read(root/'receipt.json')
    result={}
    for key,(views,mode) in methods(a.domain,a.profile).items():
        if not set(views)<=data.keys():continue
        pred={i:fuse([data[v][i] for v in views],views,mode) for i in data[views[0]]}
        result[key]=evaluate(db,pred)[0]
    combined={**singles['results'],**result}
    best=sorted(combined,key=lambda k:-combined[k]['AP'])
    print(root.name,[(k,round(combined[k]['AP'],3)) for k in best[:5]],flush=True)
    save(a.out,dict(domain=a.domain,profile=a.profile,dev=pin,source=digest(Path(__file__)),
                    single=digest(HERE/'results'/(root.name+'.json')),results=result,best=best[0]))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',type=Path,required=True)
    p.add_argument('--domain',required=True)
    p.add_argument('--profile',required=True)
    p.add_argument('--out',type=Path,required=True)
    dev(p.parse_args())
