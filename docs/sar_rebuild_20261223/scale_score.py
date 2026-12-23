"""Image-prefix-held-out score calibration. No test labels in fitting or inference."""
from pathlib import Path
import argparse,sys,json
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from pycocotools import mask as mu
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
from data import read,save,digest
import evaluate as ev
from collections import defaultdict

def parse(file):
    docs=[json.loads(t) for t in file.read_bytes().splitlines()]
    assert len(set(r['image_id'] for r in docs))==len(docs)
    assert all(len(d['coco'])<=100 and all(t['image_id']==d['image_id'] and t['category_id']==1 for t in d['coco']) for d in docs)
    return docs

def evidence(docs):
    rows=[t for d in docs for t in d['coco']]
    boxes=mu.toBbox([r['segmentation'] for r in rows])
    area=mu.area([r['segmentation'] for r in rows]).astype(float)
    assert np.all(area>0)
    score=np.clip([r['score'] for r in rows],1e-7,1-1e-7)
    x=np.log(score/(1-score))
    a=np.log(np.sqrt(area)/24)
    z=np.abs(np.log(boxes[:,2]/boxes[:,3]))
    return np.stack([np.ones(len(rows)),x,a,np.maximum(0,a),z,a*x,z*x],1)

def targets(docs,db,groups):
    gt=defaultdict(list)
    for t in db['annotations']:
        gt[t['image_id']].append(mu.merge(mu.frPyObjects(t['segmentation'],800,800)))
    target=[];fold=[]
    assert set(d['image_id'] for d in docs)==set(groups) and len(set(groups.values()))==20
    for d in docs:
        i=d['image_id']
        r=d['coco']
        if not r:continue
        assert all(x['score']>=y['score'] for x,y in zip(r,r[1:]))
        ov=mu.iou([v['segmentation'] for v in r],gt[i],[0]*len(gt[i])) if gt[i] else np.empty((len(r),0))
        flags=np.zeros(len(r))
        for threshold in np.linspace(.5,.95,10):
            taken=np.zeros(len(gt[i]),bool)
            for j,v in enumerate(ov):
                idx=np.flatnonzero((v>=threshold)&~taken)[::-1]
                if len(idx):
                    taken[idx[v[idx].argmax()]]=True
                    flags[j]+=.1
        target.extend(flags)
        fold.extend([groups[i]%5]*len(flags))
    return np.array(target),np.array(fold)
def fit(x,y):
    def fn(b):
        v=x@b
        return (np.logaddexp(0,v)-y*v).sum()+.5*b[1:]@b[1:],x.T@(expit(v)-y)+np.r_[0.,b[1:]]
    res=minimize(fn,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=500,ftol=1e-11))
    if not res.success:raise RuntimeError(res.message)
    return res.x
def output(dest,docs,s):
    idx=0
    with dest.open('x',encoding='utf8') as out:
        for d in docs:
            n=len(d['coco'])
            rows=[dict(v,score=float(t)) for v,t in zip(d['coco'],s[idx:idx+n])]
            out.write(json.dumps(dict(image_id=d['image_id'],coco=sorted(rows,key=lambda r:-r['score'])),separators=(',',':'),allow_nan=False)+'\n')
            idx+=n
    assert idx==len(s)
    return digest(dest)

def main(a):
    assert digest(a.pred)==a.pin and __debug__
    docs=parse(a.pred)
    x=evidence(docs)
    assert np.isfinite(x).all()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.split=='val':
        db,g=ev.ground_truth(a.root/'annotations/train2017.json','val')
        y,fold=targets(docs,db,g)
        assert set(fold)==set(range(5))
        reports={}
        for key,n in [('plain',2),('size',7)]:
            z=x[:,:n];s=np.zeros(len(y));rows=[]
            for f in range(5):
                m=fold==f
                b=fit(z[~m],y[~m])
                s[m]=expit(z[m]@b)
                rows.append(dict(fold=f,heldout=int(m.sum()),coeff=b.tolist()))
            full=fit(z,y)
            sha=output(a.out/(a.tag+'_'+key+'.jsonl'),docs,s)
            reports[key]=dict(sha256=sha,folds=rows,full=full.tolist(),brier=float(np.mean((y-s)**2)))
        save(a.plan,dict(tag=a.tag,training='552 validation images in 20 prefixes with five-fold held-out scores',
            source=digest(Path(__file__)),pred=a.pin,methods=reports,training_gt=ev.JPG_TRAIN))
    else:
        rec=read(a.plan)
        assert len(docs)==1962 and a.tag==rec['tag'] and digest(a.plan)==a.lock
        assert rec['source']==digest(Path(__file__))
        scores={}
        for key,row in rec['methods'].items():
            b=np.array(row['full'])
            s=expit(x[:,:len(b)]@b)
            scores[key]=output(a.out/(a.tag+'_'+key+'.jsonl'),docs,s)
        save(a.out/(a.tag+'.receipt.json'),dict(plan=a.lock,input=a.pin,scores=scores))
    print('VERIFIED',a.tag,a.split)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','out','pred','plan'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('tag','pin','split','lock'):p.add_argument('--'+name,required=name!='lock')
    a=p.parse_args()
    assert a.split in ('val','test') and a.tag.isidentifier()
    main(a)
