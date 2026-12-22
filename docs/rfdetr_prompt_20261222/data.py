"""Reconstruct the RSI4EO JPG split by official names. No TEST annotations in inference."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import sys
from hashlib import sha256
import numpy as np
import cv2
import json
from pycocotools import mask
from collections import defaultdict

NAMES={'train':'ae97cca181d4e4b8196f16722cf6a645b0af4f74b793d984515c6eb9b2f5c92a',
       'val':'30d98fd52872d87b113b6a9ce663132bc7ed67b9fd0b7656754578da3570d42d',
       'test':'6196c0253d195845f80773c5bfc6bb77ad888bb1553cd5df39d8012c167a13ed'}
TRAIN='b475bd3842b1a26f8f41a90d54406b633a0a8dce0afb2feb5b5a7ea3d77030b0'
IMAGES='dd42cbf5ef415dc152bab9160c5eb385ea33255d697fba2dddf49917eda3ee1b'
COUNT={'train':3090,'val':552,'test':1962}

def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def read(p):return json.loads(p.read_bytes())

def save(p,info):
    with p.open('x',encoding='utf8') as f:json.dump(info,f,indent=2,allow_nan=False)

def names(work,split):
    p=work/('rs_'+split+'.txt')
    rows=sorted(r.split()[0] for r in p.read_text(encoding='utf-8-sig').splitlines() if r.strip())
    assert len(rows)==len(set(rows))==COUNT[split]
    assert sha256('\n'.join(rows).encode()).hexdigest()==NAMES[split]
    return rows

def roster(root,work,split,manifest=None):
    files=names(work,split)
    if split=='test':
        assert digest(manifest)==IMAGES
        data={Path(r['file_name']).stem+'.jpg':r['image_id'] for r in read(manifest)}
        assert sorted(data)==files
    else:
        p=root/'annotations/train2017.json'
        assert digest(p)==TRAIN
        data={r['file_name']:r['id'] for r in read(p)['images']}
        assert len(data)==3642 and sorted(names(work,'train')+names(work,'val'))==sorted(data)
    return {data[f]:f for f in files}

class Archive:
    def __init__(self,root):
        self.db={}
        self.zips=[]
        for index in (1,2):
            z=ZipFile(root/('JPEGImages%d.zip'%index))
            self.zips.append(z)
            for p in z.namelist():
                if p.lower().endswith('.jpg'):
                    assert Path(p).name not in self.db
                    self.db[Path(p).name]=(z,p)
        assert len(self.db)==5604
    def image(self,f):
        z,p=self.db[f]
        data=z.read(p)
        gray=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
        assert gray.shape==(800,800)
        return gray
    def close(self):
        for z in self.zips:z.close()

def cache(a):
    files=roster(a.root,a.work,'train')
    assert len(files)==3090
    labels=defaultdict(list)
    for t in read(a.root/'annotations/train2017.json')['annotations']:
        if t['image_id'] in files:labels[t['image_id']].append(t)
    assert sum(map(len,labels.values()))==9135
    db=Archive(a.root)
    target=a.work/'fit'
    target.mkdir()
    info=dict(split='train',source=NAMES['train'],images=len(files),instances=9135,kept=0,skipped=0,files={})
    imgs=[];boxes=[];idx=[]
    def finish():
        if not imgs:return
        p=target/('%04d.npz'%len(info['files']))
        np.savez(p,pix=np.array(imgs),boxes=np.asarray(boxes,'f'),indices=np.array(idx))
        info['files'][p.name]=digest(p)
        imgs.clear();boxes.clear();idx.clear()
    for n,(iid,f) in enumerate(files.items()):
        gray=db.image(f)
        for t in labels[iid]:
            assert t['category_id']==1 and not t['iscrowd']
            r=mask.merge(mask.frPyObjects(t['segmentation'],800,800))
            x,y,w,h=map(int,mask.toBbox(r))
            if not w*h or max(w,h)>114:
                info['skipped']+=1
                continue
            x0,y0=x+w//2-64,y+h//2-64
            patch=np.zeros((3,128,128),'u1')
            x1,y1=max(0,x0),max(0,y0)
            x2,y2=min(800,x0+128),min(800,y0+128)
            s=np.s_[y1-y0:y2-y0,x1-x0:x2-x0]
            patch[0][s]=gray[y1:y2,x1:x2]
            patch[1][s]=mask.decode(r)[y1:y2,x1:x2]
            assert int(patch[1].sum())==int(mask.area(r))
            poly=[np.rint(np.array(q).reshape(-1,2)).astype(np.int32)-[x0,y0] for q in t['segmentation']]
            cv2.fillPoly(patch[2],[p.astype('i') for p in poly],1)
            boxes.append([x-x0,y-y0,w,h])
            imgs.append(patch)
            idx.append([iid,t['id']])
            info['kept']+=1
            if len(imgs)>=512:finish()
        if n%500==0:print('train',n,info['kept'],flush=True)
    finish()
    db.close()
    save(target/'cache.json',info)
    print(info['kept'],info['skipped'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for t in ['root','work']:p.add_argument('--'+t,type=Path,required=True)
    cache(p.parse_args())
