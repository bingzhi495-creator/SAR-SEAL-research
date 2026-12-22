"""Post hoc uncertainty for the already reported seven original TEST1962 arrays.
No model search. Use one shared draw of filename prefixes for every arm.
"""
from contextlib import redirect_stdout
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from io import StringIO
from pathlib import Path
from hashlib import sha256
import sys
import json
import argparse
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from official_score import populations
from deliver import h,read

KEYS=['AP']+['AP'+str(x) for x in range(50,100,5)]


def blocks(matrix,groups,weights,den):
    # As in ../rfdetr_ops_20261222/paired.py, compress each stable ranked list to TP endpoints.
    pos=np.flatnonzero(matrix)
    if not len(pos):
        return np.zeros(len(weights))
    cuts=np.r_[-1,pos[:-1]]+1
    counts=np.zeros((len(pos),weights.shape[1]),dtype=np.float64)
    np.add.at(counts,(np.repeat(np.arange(len(pos)),pos-cuts+1),groups[:pos[-1]+1]),1)
    ranked=weights@counts.cumsum(axis=0).T
    multiplier=weights[:,groups[pos]]
    correct=multiplier.cumsum(axis=1)
    precision=np.divide(correct,ranked,out=np.zeros_like(ranked),where=multiplier>0)
    curve=np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
    grid=np.linspace(0,1,101)
    out=[]
    for rec,pr in zip(correct/den[:,None],curve):
        start=np.searchsorted(rec,grid,side='left')
        out.append(pr[start[start<len(pr)]].sum()*100/101)
    return np.array(out)


def worker(job):
    key,path,digest,gt,groups,weights,den,metrics=job
    assert h(path)==digest
    with redirect_stdout(StringIO()):
        db=COCO()
        db.dataset=deepcopy(gt)
        db.createIndex()
        ev=COCOeval(db,db.loadRes(read(path)),'segm')
        ev.params.catIds=[1]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    parts=[d for d in ev.evalImgs if d is not None and d['aRng']==ev.params.areaRng[0]]
    assert not any(np.any(d['dtIgnore']) or any(d['gtIgnore']) for d in parts)
    order=np.argsort(-np.concatenate([row['dtScores'] for row in parts]),kind='stable')
    refs=np.concatenate([np.full(len(d['dtScores']),groups[d['image_id']],np.int32) for d in parts])[order]
    flags=np.concatenate([d['dtMatches']>0 for d in parts],axis=1)[:,order]
    matrix=np.array([blocks(flag,refs,weights,den) for flag in flags]).T
    assert np.max(abs(matrix[0]-ev.eval['precision'][:,:,0,0,-1].mean(1)*100))<1.e-9
    values=np.column_stack([matrix.mean(axis=1),matrix])
    assert all(abs(values[0,KEYS.index(k)]-metrics[k])<1.e-9 for k in ('AP','AP50','AP75','AP90'))
    print(key,'AP verified',values[0,0],flush=True)
    return key,values


def summarize(rows):
    lo,hi=np.quantile(rows[1:],[.025,.975],axis=0)
    return {key:dict(value=v,lo=p,hi=q) for key,v,p,q in zip(KEYS,rows[0],lo,hi)}


def run(a):
    src=HERE/'results'
    o=read(src/'official.json')
    receipts=read(src/'test_exports.json')
    assert receipts['scored_file_sha256']==h(src/'official.json')
    cfg=read(src/'plan.json')
    assert receipts['plan']==o['selection_sha256']==h(src/'plan.json')
    db,_=populations(a.archive,a.manifest)
    gt=db['official']
    prefixes={x['id']:x['file_name'].split('_')[0] for x in gt['images']}
    names=sorted(set(prefixes.values()))
    g={k:names.index(v) for k,v in prefixes.items()}
    n=len(names)
    assert len(g)==1962 and n>1
    seed=20261222
    rng=np.random.default_rng(seed)
    weights=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=1000)])
    den=weights@np.bincount([g[t['image_id']] for t in gt['annotations']],minlength=n)
    assert min(den)>0 and den[0]==5922
    jobs=[]
    for key,row in o['arms'].items():
        label=cfg['fusion']['candidate'] if key=='fusion' else key
        p=a.dest/('TEST1962_'+label+'_PRIVATE.coco.json')
        jobs.append((key,p,receipts['exports'][label]['coco_sha256'],gt,g,weights,den,row['official']['metrics']))
    with ProcessPoolExecutor(a.workers) as pool:
        data=dict(pool.map(worker,jobs))
    scores={group:np.mean([data[k] for k in obj['members']],axis=0) for group,obj in o['groups'].items()}
    scores['fusion']=data['fusion']
    differences={k+'_vs_stock':summarize(v-scores['stock']) for k,v in scores.items() if k!='stock'}
    differences['image_wider_vs_shuffle']=summarize(scores['image_wider']-scores['shuffle'])
    output=dict(status='post hoc descriptive intervals conditional on fixed predictions',
        split='TEST1962 original',images=1962,annotations=5922,seed=seed,draws=1000,
        groups=n,grouping='image filename prefix before first underscore; not proven independent',
        scoring='COCO segmentation, percentage points, stable weighted TP endpoints',
        source=h(src/'official.json'),weights_sha256=sha256(weights.astype('<i4').tobytes()).hexdigest(),
        estimates={k:summarize(v) for k,v in scores.items()},differences=differences)
    with a.out.open('x',encoding='utf8') as stream:
        json.dump(output,stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(n,'groups',[(k,x['AP']) for k,x in differences.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('dest','manifest','archive','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--workers',type=int,default=3)
    run(p.parse_args())
