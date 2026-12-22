"""DEV-only error analysis. Count individual GT coverage, never AP or COCO recall.

Compare the same top 100 clusters: any source mask vs the mask actually emitted.
No assignment, no oracle model is exported. No TEST inputs are accepted.
"""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
from contextlib import ExitStack
from itertools import zip_longest
import sys
import json
import argparse
import numpy as np
from pycocotools import mask

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'rfdetr_geofield_20261221'/'real')]
from combine import SETS, STOCK, clusters, read
import metrics as m


def checked(path,digest):
    if sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('DEV identity mismatch')
    return path


def overlap(dets,gt):
    if not dets:
        return np.zeros((0,len(gt)))
    return mask.iou([d['segmentation'] for d in dets],gt,[0]*len(gt))


def collect(a):
    base=a.dest/'dev'
    cfg=read(HERE/'results/plan.json')
    assert sha256((HERE/'results/plan.json').read_bytes()).hexdigest()==a.pin
    log=read(base/'lock.json')
    assert log['plan']==a.pin and log['split']=='dev'
    selector=cfg['fusion']
    gt,groups=m.ground_truth(a.root,'dev')
    truth=defaultdict(list)
    for ann in gt['annotations']:
        assert not ann.get('iscrowd',0)
        truth[ann['image_id']].append(mask.merge(mask.frPyObjects(ann['segmentation'],800,800)))
    ff=log['arms']['fusion']
    assert ff['sha256']==selector['reference']
    paths=[checked(base/ff['file'],selector['reference'])]
    arm=selector['arm']
    for view in SETS[selector['views']]:
        for s in ('5202','5203'):
            paths.append(checked(base/s/view/arm/STOCK,cfg['dev'][s][view][arm]))
    seen=set()
    rows=[]
    with ExitStack() as stack:
        files=[stack.enter_context(p.open('rb')) for p in paths]
        for lines in zip_longest(*files):
            assert all(lines)
            fused,*views=[json.loads(line) for line in lines]
            iid=fused['image_id']
            assert iid not in seen and iid in groups and all(b['image_id']==iid for b in views)
            seen.add(iid)
            targets=truth[iid]
            if not targets:
                continue
            top=clusters([b['coco'] for b in views])[:100]
            final=fused['coco']
            assert len(top)==len(final)
            assert all(t[0]==d['score'] for t,d in zip(top,final))
            actual=overlap(final,targets)
            pool=[d for _,_,members in top for d in members]
            ends=np.cumsum([0]+[len(t[2]) for t in top])
            if pool:
                best=np.maximum.reduceat(overlap(pool,targets),ends[:-1],axis=0)
                idx=actual.argmax(0)
                nearest=best[idx,np.arange(len(targets))]
            else:
                best=actual
                nearest=np.zeros(len(targets))
            for i,rle in enumerate(targets):
                rows.append([int(mask.area(rle)),groups[iid],actual[:,i].max(initial=0),
                             best[:,i].max(initial=0),nearest[i]])
    assert seen==groups.keys() and len(rows)==1782
    return np.array(rows).T


def report(a):
    area,source,fused,members,same=collect(a)
    assert (members>=same).all()
    details={}
    for label,cond in [('all',area>=0),('1_255',(area>0)&(area<256)),('256_1023',(area>=256)&(area<1024)),
                       ('1024_plus',area>=1024),('empty',area==0)]:
        row=dict(objects=int(cond.sum()))
        for value in [50,75,80,85,90,95]:
            ok=cond&(fused>=value/100)
            any_view=cond&(members>=value/100)
            lost=any_view&~ok
            same_cluster=lost&(same>=value/100)
            gained=ok&~any_view
            row[str(value)]=dict(fusion_hits=int(ok.sum()),any_member_hits=int(any_view.sum()),
                both=int((any_view&ok).sum()),fusion_only=int(gained.sum()),member_only=int(lost.sum()),
                member_only_in_best_output_cluster=int(same_cluster.sum()),
                prefixes_with_loss=int(len(set(source[lost]))),prefixes_with_gain=int(len(set(source[gained]))))
            assert ok.sum()+lost.sum()==any_view.sum()+gained.sum()
        details[label]=row
    assert sum(v['objects'] for k,v in details.items() if k!='all')==1782
    result=dict(split='HRSID PNG DEV705',plan=a.pin,images=705,objects=1782,groups=28,
                unit='counts of GT instances, not AP; no one-to-one matching',
                definition='Compare all fused masks with unregistered member masks in the same 100 retained clusters. '
                    'Best output cluster maximizes IoU of its fused mask to that GT. Bins use raster area.',
                coverage=details)
    with a.out.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print(details['all'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('root','dest','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--pin',required=True)
    report(parser.parse_args())
