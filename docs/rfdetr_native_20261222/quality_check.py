"""Verify the exploratory quality controls and summarize DEV matched-object errors."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from itertools import zip_longest
import sys
import json
import numpy as np
from scipy.stats import spearmanr
from pycocotools import mask
from collections import Counter
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'rfdetr_geofield_20261221'/'real')]
import metrics as m
from quality_dev import read,STOCK,h,ARMS,RANK


def check(a):
    path=a.dest/'quality'
    report=read(HERE/'results/quality/summary.json')
    base=report['results']['quality_base']
    assert base['sha256']==read(HERE/'results/plan.json')['fusion']['reference']
    info=read(path/'export.json')
    assert info['fit_sha256']==h(a.dest/'qfit/summary.json')
    gt,_=m.ground_truth(a.root,'dev')
    truth={t['id']:mask.merge(mask.frPyObjects(t['segmentation'],800,800)) for t in gt['annotations']}
    sizes={i['id']:[800,800] for i in gt['images']}
    native,digest=m.predictions(path/'base',sizes)
    scores,hits=m.coco_score(gt,native)
    assert scores==base['metrics'] and digest==base['sha256']
    del native
    data=[]
    seen=set()
    changed=Counter()
    def key(d):
        return d['segmentation']['counts']
    with ExitStack() as stack:
        streams=[]
        for k in ARMS:
            f=path/k/STOCK
            assert h(f)==info['arms'][k]['sha256']==report['results']['quality_'+k]['sha256']
            streams.append(stack.enter_context(f.open('rb')))
        streams.append(stack.enter_context((path/'diagnostics_PRIVATE.jsonl').open('rb')))
        for lines in zip_longest(*streams):
            assert all(lines)
            rows=dict(zip(ARMS,map(json.loads,lines[:-1])))
            iid,q=json.loads(lines[-1])
            assert iid not in seen
            seen.add(iid)
            b=rows['base']
            assert all(t['image_id']==iid and t['native_ranks']==b['native_ranks'] for t in rows.values())
            assert len(q)==len(b['coco'])
            for k in RANK:
                assert Counter(map(key,rows[k]['coco']))==Counter(map(key,b['coco']))
            for k,ref in [('weight','base'),('pick','base'),('both','rank')]:
                assert all(t['score']==r['score'] for t,r in zip(rows[k]['coco'],rows[ref]['coco']))
            assert Counter(map(key,rows['weight']['coco']))==Counter(map(key,rows['both']['coco']))
            for k in ('pick','weight'):
                changed[k]+=sum(key(t)!=key(r) for t,r in zip(rows[k]['coco'],b['coco']))
            for j,(rank,d) in enumerate(zip(b['native_ranks'],b['coco'])):
                assert q[j][0]==d['score']
                aid=hits.get((iid,rank))
                if aid:
                    iou=mask.iou([d['segmentation']],[truth[aid]],[0])[0,0]
                    assert iou>=.5
                    data.append([*q[j],iou])
    assert set(sizes)==seen and len(data)==len(hits)
    records=np.array(data)
    results={}
    for i,k in enumerate(['base_score','shape','full','permuted']):
        order=np.argsort(records[:,i],kind='stable')
        results[k]=dict(spearman=float(spearmanr(records[:,i],records[:,-1])[0]),
            mean_iou_by_ordered_fifth=[float(records[ix,-1].mean()) for ix in np.array_split(order,5)])
    out=dict(split='DEV705',images=len(seen),detections=base['detections'],matches50=len(data),
             matched_only=True,correlations=results,changed_masks=changed,
             invariant_score_lists=['weight','pick'],invariant_mask_multisets=list(RANK))
    with a.out.open('x',encoding='utf-8') as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write('\n')
    print(len(data),changed,{k:v['spearman'] for k,v in results.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('dest','root','out'):p.add_argument('--'+k,type=Path,required=True)
    check(p.parse_args())
