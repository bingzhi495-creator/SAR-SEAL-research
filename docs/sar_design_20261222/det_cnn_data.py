"""Construct a private cache from TRAIN only. Evaluation consumes VAL only."""
from pathlib import Path
from collections import defaultdict
import argparse
import sys
import os
import time
import numpy as np
from pycocotools import mask
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
from data import Archive, NAMES, TRAIN, read, digest, names, save
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


def arguments():
    p = argparse.ArgumentParser()
    for arg in ('root', 'lists', 'work'):
        p.add_argument('--' + arg, required=True, type=Path)
    return p


def rosters(args, split):
    if split not in ('train','val'):
        raise ValueError('Only train and val')
    source = args.root / 'annotations/train2017.json'
    if digest(source) != TRAIN:
        raise ValueError('Not the HRSID JPG training labels')
    db = read(source)
    chosen = set(names(args.lists, split))
    rows = {x['id']: x for x in db['images'] if x['file_name'] in chosen}
    assert len(rows) == len(chosen)
    anns = [x for x in db['annotations'] if x['image_id'] in rows]
    assert len(anns) == dict(train=9135, val=1912)[split]
    assert all(x['category_id']==1 and not x.get('iscrowd') for x in anns)
    return dict(images=list(rows.values()),annotations=anns,categories=db['categories'])


def make(args):
    start = time.perf_counter()
    db = rosters(args,'train')
    folder = args.work/'train'
    folder.mkdir(parents=True)
    ids = [x['id'] for x in db['images']]
    grouped = defaultdict(list)
    for ann in db['annotations']:
        grouped[ann['image_id']].append(ann)
    images = np.lib.format.open_memmap(folder/'images.npy', mode='w+', dtype=np.uint8, shape=(len(ids),800,800))
    areas = np.lib.format.open_memmap(folder/'foreground.npy', mode='w+', dtype=np.uint8, shape=(len(ids),400,400))
    bboxes = []
    empty = 0
    zips = Archive(args.root)
    for i,item in enumerate(db['images']):
        images[i] = zips.image(item['file_name'])
        masks, boxes = [],[]
        for target in grouped[item['id']]:
            rle = mask.merge(mask.frPyObjects(target['segmentation'],800,800))
            x,y,w,h = mask.toBbox(rle)
            if min(w,h) <= 0:
                empty += 1
                continue
            boxes.append([x,y,x+w,y+h])
            masks.append(rle)
        bboxes.append(boxes)
        if masks:
            union = mask.decode(mask.merge(masks))
            areas[i] = cv2.resize(union*255,(400,400),interpolation=cv2.INTER_AREA)
        else:
            areas[i] = 0
        if (i+1)%500==0:
            print('cached',i+1,round(time.perf_counter()-start,1),flush=True)
    zips.close()
    images.flush()
    areas.flush()
    del images,areas
    files = {name: digest(folder/name) for name in ('images.npy','foreground.npy')}
    save(folder/'train.json',dict(ids=ids,boxes=bboxes,split='train',names=NAMES['train'],source=TRAIN,
            instances=sum(map(len,bboxes)),empty=empty,files=files,seconds=time.perf_counter()-start))
    print('cache ready',len(ids),sum(map(len,bboxes)),empty,flush=True)


if __name__=='__main__':
    make(arguments().parse_args())
