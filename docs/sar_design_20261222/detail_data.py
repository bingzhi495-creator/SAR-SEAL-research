"""Train-only raw chip stream for the native vertex residual head."""
import argparse,sys
from pathlib import Path
import cv2
import numpy as np
from pycocotools import mask
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crops import read,roster,digest,save,Archive,NAMES,rect,extract

def native(im,origin):
    x,y=origin
    t=np.zeros((128,128),dtype=im.dtype)
    l,r=max(0,x),min(800,x+128)
    u,d=max(0,y),min(800,y+128)
    t[u-y:d-y,l-x:r-x]=im[u:d,l:r]
    return t

def create(a):
    cv2.setNumThreads(1)
    folder=a.work/'native'
    folder.mkdir()
    files=roster(a.root,a.work,'train')
    rng=np.random.default_rng(7314)
    db=Archive(a.root)
    ann=defaultdict(list)
    for r in read(a.root/'annotations/train2017.json')['annotations']:
        if r['image_id'] in files:ann[r['image_id']].append(r)
    pix=[];targets=[];crops=[];bins={}
    pos=skip=0
    def emit():
        if not pix:return
        p=folder/('%04d.npz'%len(bins))
        np.savez(p,images=np.asarray(pix),geometry=np.asarray(crops,'f'),native=np.asarray(targets,'u1'))
        bins[p.name]=digest(p)
        pix.clear();targets.clear();crops.clear()
    for i,(iid,key) in enumerate(files.items()):
        im=db.image(key)
        for t in ann[iid]:
            b=np.array(t['bbox'],'f')
            wh=b[2:]
            if wh.max()>108:skip+=1;continue
            truth=mask.decode(mask.merge(mask.frPyObjects(t['segmentation'],800,800)))
            if not truth.any():skip+=1;continue
            poly=np.rint(np.array(t['segmentation'][0]).reshape(-1,2)).astype('i')
            v=np.zeros_like(im)
            cv2.fillPoly(v,[poly],1)
            amp=rng.uniform(.3,1.3)
            mid=b[:2]+wh/2+np.clip(rng.normal(0,amp*(wh*.052+.4)),-6,6)
            noisy=wh*np.exp(rng.normal(0,.12*amp,2).clip(-.36,.36))
            g=rect(np.r_[mid-noisy/2,noisy])
            g[:2]+=.035*g[2]
            g[2]*=.93
            orig=np.rint(mid-64).astype(int)
            pix.append(extract(im,g,160))
            targets.append(np.stack([native(a,orig)for a in [im,truth,v]]))
            crops.append([*noisy,*(g[:2]-orig),g[2]])
            pos+=1
            if len(pix)==256:emit()
        if (i+1)%500==0:print(i+1,pos,flush=True)
    emit()
    db.close()
    assert pos+skip==9135
    save(folder/'index.json',dict(train=NAMES['train'],seed=7314,source=digest(Path(__file__)),bins=bins,kept=pos,skipped=skip))
    print(pos,skip)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','root'):p.add_argument('--'+k,required=True,type=Path)
    create(p.parse_args())
