"""Consolidate the observed boxes in a fixed view order. No annotations."""
import sys,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import read,digest,save,NAMES,COUNT

R=['grown_r101_full','r101_full']
A=['dinov2_detector_full','sat_detector_fixed']
V=['1024_0','1280_1','1024_2','1280_3']
SOURCES={'r':{m:V for m in R},'hybrid':{**{m:V for m in R},**{m:['1024_0','1024_2'] for m in A}},
         'fast':{m:V[:2] for m in R}}
SOURCES['plus']={**SOURCES['hybrid'],'r50_micro_full':['1024_0']}
SOURCES['mix']={**SOURCES['r'],**{m:['1024_0'] for m in A}}
SOURCES['rr']={**SOURCES['r'],'r50_micro_full':['1024_0']}

def cluster(views,threshold=.55):
    total=sum(w for dets,w in views)
    entries=sorted([(float(d[-1]),np.array(d[:4],np.float32),w,i)
                    for i,(dets,w) in enumerate(views) for d in dets],key=lambda z:-z[0])
    n=len(entries)
    centers=np.zeros((n,4),'f')
    sums=np.zeros_like(centers)
    weights=np.zeros(n,'f')
    support=np.zeros((n,len(views)),np.float64)
    count=0
    for s,box,w,i in entries:
        if not np.all(box[2:]>box[:2]):continue
        j=count
        if count:
            others=centers[:count]
            lo=np.maximum(box[:2],others[:,:2])
            hi=np.minimum(box[2:],others[:,2:])
            overlap=np.prod(np.maximum(hi-lo,0),axis=1)
            area=np.prod(others[:,2:]-others[:,:2],axis=1)+np.prod(box[2:]-box[:2])
            iou=overlap/np.maximum(area-overlap,1e-7)
            best=iou.argmax()
            if iou[best]>threshold:j=best
        if j==count:count+=1
        support[j,i]=max(support[j,i],s*w)
        sums[j]+=box*(s*w)
        weights[j]+=s*w
        centers[j]=sums[j]/weights[j]
    result=[]
    for i in range(count):
        row=support[i]
        result.append([*(float(f) for f in centers[i]),float(row.sum()/total),int((row>0).sum())])
    return sorted(result,key=lambda d:-d[4])[:180]

def make(a):
    views=[]
    files={}
    src=SOURCES[a.recipe]
    ids=None
    for model,tags in src.items():
        weight=.375 if model=='r50_micro_full' else .25
        for tag in tags:
            p=a.work/'boxes'/a.split/(model+'_'+tag+'.json')
            data=read(p)
            assert data['name']==model and tag==str(data['size'])+'_'+str(data['rotation'])
            assert data['roster']==NAMES[a.split] and len(data['boxes'])==COUNT[a.split]
            if ids is None:ids=list(data['boxes'])
            assert list(data['boxes'])==ids
            files[p.stem]=digest(p)
            views.append((data['boxes'],weight/len(tags)))
    allboxes={}
    for iid in ids:
        rows=cluster([(v[iid],wt) for v,wt in views])
        allboxes[iid]=[r for r in rows if r[4]>=a.floor]
    meta=dict(split=a.split,recipe=a.recipe,sources=files,floor=a.floor,images=len(ids),
              detections=sum(map(len,allboxes.values())),roster=NAMES[a.split])
    print(meta['images'],meta['detections'])
    a.out.mkdir(parents=True)
    save(a.out/'proposals.json',dict(meta=meta,boxes=allboxes))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--recipe',choices=list(SOURCES),required=True)
    p.add_argument('--floor',type=float,default=.015)
    make(p.parse_args())
