"""Use high-resolution agreement solely as evidence for ranking a completed ensemble.
No labels, retraining, new detections, or mask editing in this script.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from pycocotools import mask
from hashlib import sha256

STOCK='STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl'
HISTORICAL='cb227aff0378353511172c81de2f0409ce30a2c1a3faa204cf76b41a3e37ba7e'


def read(path,expected):
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==expected
    blocks={}
    for b in map(json.loads,raw.splitlines()):
        iid=b['image_id']
        assert iid not in blocks
        rows=b['coco']
        assert len(rows)<=100 and all(d['image_id']==iid and d['category_id']==1 and
            d['segmentation']['size']==[800,800] for d in rows)
        assert np.all(np.diff([d['score'] for d in rows])<=0)
        blocks[iid]=rows
    assert len(blocks)==705
    return blocks


def best(prior,other):
    # One independent match per original candidate, then a stricter assignment
    # consuming at most one high-resolution detection in prior score order.
    n=len(prior)
    raw=np.zeros((n,3))
    if not other:
        return raw
    ious=mask.iou([d['segmentation'] for d in prior],[d['segmentation'] for d in other],[0]*len(other))
    prob=np.asarray([d['score'] for d in other])
    weighted=ious*prob[None,:]
    raw[:,0]=weighted.max(1)
    raw[:,1]=ious.max(1)
    weighted[ious<.50]=0.
    for j in range(n):
        k=int(weighted[j].argmax())
        if weighted[j,k]>0:
            raw[j,2]=weighted[j,k]
            weighted[:,k]=0
    return raw


def run(a):
    prior=read(a.prior/'joint/plain50_ps30'/STOCK,HISTORICAL)
    meta=dict(original=HISTORICAL,inputs={},arms={},images=705,split='dev')
    sources=[]
    for seed in ('5202','5203'):
        folder=a.work/seed/a.source
        digest=json.loads((folder/'scores.json').read_bytes())[a.arm]['sha256']
        audit=json.loads((folder/'dev/export.json').read_bytes())
        if a.direct:
            assert a.arm=='dev' and audit['sha256']==digest
            source=folder/'dev'/STOCK
        else:
            assert digest==audit['arms'][a.arm]['sha256']
            source=folder/'dev'/a.arm/STOCK
        sources.append(read(source,digest))
        assert sources[-1].keys()==prior.keys()
        meta['inputs'][seed]=dict(case=a.source,arm=a.arm,sha256=digest)
    root=a.work/a.name
    root.mkdir()
    p=np.asarray([[d['score'] for d in row] for row in prior.values()])
    assert p.shape==(705,100)
    q=np.array([np.mean([best(block,s[iid]) for s in sources],0) for iid,block in prior.items()])
    assert np.all((q>=0)&(q<=1))
    def export(tag,scores):
        out=root/tag
        out.mkdir()
        moved=0
        with (out/STOCK).open('xb') as fp:
            for i,(iid,block) in enumerate(prior.items()):
                order=np.argsort(-scores[i],kind='stable')
                moved+=int(np.count_nonzero(order!=np.arange(100)))
                rec=dict(image_id=iid,native_ranks=list(range(1,101)),coco=[
                    dict(block[k],score=float(scores[i,k])) for k in order])
                fp.write((json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n').encode())
        meta['arms'][tag]=dict(detections=70500,moved=moved,sha256=sha256((out/STOCK).read_bytes()).hexdigest())
        print(tag,moved,flush=True)
    export('prior',p)
    for i,label in enumerate(['max','overlap','unique']):
        weights=(.1,.25,.4)
        if a.extend:
            weights=(.1,.25,.4,.5,.6,.7,.8) if label=='unique' else (.4,)
        for w in weights:
            export(label+str(round(100*w)),(1-w)*p+w*q[:,:,i])
        if not a.extend:
            export(label+'mul',p*np.exp(-.4*(1-q[:,:,i])))
    (root/'export.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('prior','work'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--name',default='multi_score')
    p.add_argument('--source',default='g624')
    p.add_argument('--arm',default='lower')
    p.add_argument('--direct',action='store_true')
    p.add_argument('--extend',action='store_true')
    run(p.parse_args())
