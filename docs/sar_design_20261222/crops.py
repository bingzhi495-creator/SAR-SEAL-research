"""Build train-only ship crops. No model-derived pseudo masks or proposals."""
from pathlib import Path
import sys, argparse, json
import cv2
import numpy as np
from pycocotools import mask
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rfdetr_prompt_20261222'))
from data import read,save,roster,digest,Archive,NAMES

SIZE=192
def width(box):
    return max(80.,1.75*max(box[2:])+8.)

def rect(box):
    x,y,w,h=box
    side=width(box)
    return np.array([x+w*.5-side*.5,y+h*.5-side*.5,side],np.float32)

def extract(im,geo,n=SIZE,coco=False):
    x,y,side=geo
    z=n/side
    offset=1. if coco else .5
    mat=np.asarray([[z,0,(offset-x)*z-.5],[0,z,(offset-y)*z-.5]],np.float32)
    return cv2.warpAffine(im,mat,(n,n),flags=cv2.INTER_LINEAR)

def prepare(a):
    cv2.setNumThreads(1)
    ids=roster(a.root,a.work,'train')
    g=defaultdict(list)
    for row in read(a.root/'annotations/train2017.json')['annotations']:
        if row['image_id'] in ids:
            assert row['category_id']==1 and not row['iscrowd'] and len(row['segmentation'])==1
            g[row['image_id']].append(row)
    assert len(ids)==3090 and sum(map(len,g.values()))==9135
    folder=a.work/'chips'
    folder.mkdir()
    rng=np.random.default_rng(6142)
    db=Archive(a.root)
    pix=[];labels=[];files={}
    positives=negatives=zero=0
    def flush():
        if not pix:return
        p=folder/('%04d.npz'%len(files))
        np.savez(p,pix=np.array(pix),labels=np.asarray(labels,np.float32))
        files[p.name]=digest(p)
        pix.clear();labels.clear()
    empty=np.zeros((SIZE,SIZE),np.uint8)
    for i,(iid,f) in enumerate(ids.items()):
        image=db.image(f)
        boxes=np.asarray([row['bbox']for row in g[iid]],dtype=np.float32).reshape(-1,4)
        for row,box in zip(g[iid],boxes):
            x,y,s=geo=rect(box)
            poly=np.asarray(row['segmentation'][0]).reshape(-1,2).round().astype('i')
            fill=np.zeros((800,800),'u1')
            cv2.fillPoly(fill,[poly],255)
            rle=mask.merge(mask.frPyObjects(row['segmentation'],800,800))
            target=mask.decode(rle)*255
            if not target.any():zero+=1;continue
            pix.append(np.stack([extract(image,geo),extract(target,geo,coco=True),extract(fill,geo)]))
            labels.append([*box[2:],s,1,iid,row['id']])
            positives+=1
            if len(pix)>=256:flush()
        # Hard background anchors on bright clutter with no intersection with labeled ships.
        for _ in range(1):
            pts=rng.uniform(0,800,(32,2))
            wh=np.exp(rng.uniform(np.log(7),np.log(58),(32,2)))
            if len(boxes):
                d=np.abs(pts[:,None]-boxes[:,:2]-boxes[:,2:]*.5)-(wh[:,None]+boxes[:,2:])*.5-3
                good=(d.max(2)>0).all(1)
                pts=pts[good];wh=wh[good]
            if not len(pts):continue
            j=image[pts[:,1].astype(int),pts[:,0].astype(int)].argmax()
            box=np.r_[pts[j]-wh[j]*.5,wh[j]]
            geo=rect(box)
            pix.append(np.stack([extract(image,geo),empty,empty]))
            labels.append([*box[2:],geo[2],0,iid,-1])
            negatives+=1
            if len(pix)>=256:flush()
        if (i+1)%500==0:print(i+1,positives,negatives,flush=True)
    flush()
    db.close()
    save(folder/'index.json',dict(roster=NAMES['train'],images=len(ids),total=9135,positive=positives,empty=zero,
           negative=negatives,size=SIZE,chunks=files,source=digest(Path(__file__))))
    print('ready',positives,zero,negatives)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['work','root']:p.add_argument('--'+k,type=Path,required=True)
    prepare(p.parse_args())
