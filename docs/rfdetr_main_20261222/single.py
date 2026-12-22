"""Quality transfer to the previous single-view NORA result. No membership or mask edits."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
from pycocotools import mask
sys.path.insert(0,str(Path(__file__).resolve().parent))
import consensus as c
import transfer as tr


def run(a,s):
    path=a.extra/'stack'/('single'+str(s)[-1])/(str(s)+'_native_meanF')/'both25'/'RERANKED_PREDICTIONS_PRIVATE.jsonl'
    raw=path.read_bytes()
    blocks=list(map(json.loads,raw.splitlines()))
    ids={r['image_id'] for r in blocks}
    table,meta=tr.query_table(a.extra,a.work,s,ids)
    idx,receipt=c.read_index(a.extra,a.work,s,ids)
    sources=['gray','lie','ps']
    details={k:c.read_masks(a.work,s,k,idx,receipt) for k in sources}
    cases={'prior':(0,0,None)}
    for h,name in enumerate(tr.HEADS[:3]):
        for pct in (30,50,65,80):
            cases[name+str(pct)]=(h,pct/100,None)
    for k in sources:
        for pct in (50,65):
            cases['plain'+str(pct)+'_'+k+'30']=(0,pct/100,k)
    out=a.work/str(s)/'single/dev'
    out.mkdir(parents=True)
    for t in cases:
        (out/t).mkdir()
    used=set()
    assert len(blocks)==len(ids)==705
    for b in blocks:
        iid=b['image_id']
        det=b['coco']
        keys=[(iid,s,r,q) for r,q in zip(b['native_ranks'],b['native_ids'],strict=True)]
        assert len(keys)==len(det)==len(set(keys)) and not used.intersection(keys)
        used.update(keys)
        p=tr.probability([d['score'] for d in det],(len(keys),))
        assert np.all(np.diff(p)<=0)
        q=np.asarray([table[k] for k in keys]).reshape(-1,3)
        agree={k:np.exp(-.3*(1-np.array([mask.iou([d['segmentation']],[details[k][key]],[0])[0,0]
                for d,key in zip(det,keys,strict=True)]))) for k in sources}
        for t,(h,alpha,field) in cases.items():
            scores=(1-alpha)*p+alpha*q[:,h]
            if field:
                scores*=agree[field]
            order=np.argsort(-scores,kind='stable')
            r=dict(image_id=iid,native_ranks=list(range(1,len(keys)+1)),
                   coco=[dict(det[j],score=float(scores[j])) for j in order])
            with (out/t/tr.STOCK).open('ab') as f:
                f.write((json.dumps(r,separators=(',',':'),allow_nan=False)+'\n').encode())
    assert used==table.keys()
    arms={k:dict(sha256=sha256((out/k/tr.STOCK).read_bytes()).hexdigest(),detections=len(used),
                head=tr.HEADS[h],alpha=alpha,agreement=field) for k,(h,alpha,field) in cases.items()}
    info=dict(seed=s,split='dev',images=len(ids),arms=arms,quality=meta,prior_sha256=sha256(raw).hexdigest(),
              prior='native_meanF/both25',fixed_membership=True,penalty_if_enabled=.3)
    (out/'export.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(s,len(arms),len(used),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['extra','work']:
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    for seed in (5202,5203):
        run(a,seed)
