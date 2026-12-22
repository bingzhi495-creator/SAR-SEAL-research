"""Build local per-instance chips from completed RF-DETR predictions. No DEV labels."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from pycocotools import mask
from rank import m, fit_gt, FIT_SHA, GT, pinned

SIDE = 32
FLOOR = .08


def fit_set(a):
    truth = fit_gt(a.root)
    names = {i['id']: i['file_name'] for i in truth['images']}
    dets, sha = m.predictions(a.fit, {i:[800,800] for i in names})
    assert sha == FIT_SHA
    refs = {r['image_id']: r for r in map(json.loads,(a.fit/'QUERIES_PRIVATE.jsonl').read_bytes().splitlines())}
    labels = defaultdict(list)
    for gt in truth['annotations']:
        assert not gt['iscrowd']
        labels[gt['image_id']].append(mask.merge(mask.frPyObjects(gt['segmentation'],800,800)))

    def read(i):
        assert names[i] == refs[i]['native_basename']
        return (a.root/Path(GT).parent/names[i]).read_bytes(), refs[i]['encoded_sha256']
    return list(dets.values()), labels, read, set(names.values())


def resize(x):
    return cv2.resize(x.astype('float32'),(SIDE,SIDE),interpolation=cv2.INTER_LINEAR)


def sdf(x):
    return (cv2.distanceTransform(x,cv2.DIST_L2,5)-cv2.distanceTransform(1-x,cv2.DIST_L2,5)
            - (x.astype('float32')-.5))


def chips(dets, labels, read, path):
    batches = defaultdict(list)
    for idx,d in enumerate(dets):
        if d['score'] >= FLOOR:
            batches[d['image_id']].append((idx,d))
    rows, records, crops, targets = [], [], [], []
    for iid, group in batches.items():
        data, digest = read(iid)
        assert sha256(data).hexdigest()==digest
        gray = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
        assert gray.shape==(800,800)
        truth = labels[iid] if labels is not None else []
        for idx,d in group:
            rle = d['segmentation']
            x,y,w,h = map(int,mask.toBbox(rle))
            if min(w,h)<3 or max(w,h)>160:
                continue
            side = max(18,int(np.ceil(max(w,h)*1.4))+4)
            left = min(800-side,max(0,x+(w-side)//2))
            top = min(800-side,max(0,y+(h-side)//2))
            sl = np.s_[top:top+side,left:left+side]
            chip = mask.decode(rle)[sl].copy()
            # Pad before computing distances for instances at the frame boundary.
            signed = sdf(np.pad(chip,1))[1:-1,1:-1]
            distance = resize(signed)*SIDE/side
            gray_f = resize(gray[sl])/255
            local = (gray_f-gray_f.mean())/max(.04,gray_f.std())
            xchip = np.stack([gray_f,local.clip(-4,4),resize(chip),
                              distance.clip(-6,6)/3,np.full_like(distance,d['score']),
                              np.full_like(distance,np.log(side/48))])
            rows.append(idx)
            records.append([left,top,side])
            crops.append(xchip)
            if labels is not None:
                iou = mask.iou([rle],truth,[0]*len(truth))[0] if truth else np.zeros(1)
                best = float(iou.max())
                tile = resize(mask.decode(truth[int(iou.argmax())])[sl]) if best>=.3 else np.zeros_like(distance)
                targets.append((best,tile))
    content = dict(ids=np.asarray(rows),regions=np.asarray(records),x=np.stack(crops))
    if labels is not None:
        content.update(iou=np.array([t[0] for t in targets],np.float32),y=np.stack([t[1] for t in targets]))
        print('IoU >= .3', int((content['iou']>=.3).sum()),flush=True)
    with path.open('xb') as stream:
        np.savez(stream,**content)
    print(path.name,len(rows),'from',len(batches),'images',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['root','fit','archive','work','base']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tag',default='share')
    a=p.parse_args()
    a.work.mkdir(exist_ok=True,parents=True)
    dets,labels,read,names=fit_set(a)
    if a.tag=='share':
        chips(dets,labels,read,a.work/'fit.npz')
    manifest=pinned(a.root/m.DEV/'DEV_IMAGE_ONLY_MANIFEST_PRIVATE.json',
                    '39a40d089d4a54448fe6efca8ea5cc98ad1eb7c0587815f3dd9a3b097173e78f')
    refs={r['image_id']: r for r in manifest}
    assert len(refs)==705 and names.isdisjoint(Path(r['member']).name for r in manifest)
    if a.tag=='share':
        dev=pinned(a.base,'219a284f67f0a19495a0ce9179b195a78824b3457f7a68e6cfb0aef028f1de5c')
    else:
        rows,_=m.predictions(a.base,{i:[800,800] for i in refs})
        dev=list(rows.values())
        with (a.work/(a.tag+'.json')).open('x') as f:
            json.dump(dev,f,separators=(',',':'),allow_nan=False)
    with ZipFile(a.archive) as z:
        def read_dev(i):
            return z.read(refs[i]['member']),refs[i]['encoded_sha256']
        chips(dev,None,read_dev,a.work/(a.tag+'.npz'))
