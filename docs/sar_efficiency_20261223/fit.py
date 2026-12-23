"""Select rankers only on grouped out-of-fold validation scores. No test annotations."""
from pathlib import Path
import argparse,sys,json,pickle
from collections import defaultdict
import numpy as np
from pycocotools import mask as mu
from scipy.special import expit
from scipy.optimize import minimize
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evidence, ranking, scale_score
from evidence import read,digest,save
import evaluate as ev

def unpack(inp):
    rec=read(inp.with_suffix('.json'))
    assert digest(inp)==rec['sha256'] and rec['source']==digest(HERE/'extract.py')
    # Private intermediate written by extract.py. Only use own local files.
    with inp.open('rb') as f:
        data=[pickle.load(f) for i in range(rec['images'])]
        assert not f.read()
    return rec,data

def learn(z,y,n,ordinal):
    x=z[:,:n]
    center=x.mean(0);scale=x.std(0).clip(.065)
    center[0]=0;scale[0]=1
    x=np.clip((x-center)/scale,-5,5)
    def fit(target):
        def fn(b):
            v=x@b
            return (np.logaddexp(0,v)-target*v).sum()+4*b[1:]@b[1:],x.T@(expit(v)-target)+np.r_[0.,8*b[1:]]
        res=minimize(fn,np.zeros(n),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10})
        if not res.success:raise ValueError(res.message)
        return res.x.tolist()
    targets=[y] if not ordinal else [np.clip(y*10-j,0,1) for j in range(10)]
    return dict(features=n,center=center.tolist(),scale=scale.tolist(),coeff=[fit(t) for t in targets])

METHODS={'score':(2,False),'size':(7,False),'quality':(16,False),'stability':(26,False),
         'quality10':(16,True),'stability10':(26,True)}

def calibration(docs,x,db,groups):
    # Match in old query order. Auxiliary alternatives are only used for evaluation.
    primary=x[:,-1]==1.
    pdocs=[];i=0
    for d in docs:
        n=len(d['coco'])
        pdocs.append(dict(image_id=d['image_id'],coco=[v for v,keep in zip(d['coco'],primary[i:i+n]) if keep]))
        i+=n
    assert i==len(x) and np.isfinite(x).all()
    y,foldp=scale_score.targets(pdocs,db,groups)
    folds=np.repeat([groups[d['image_id']]%5 for d in docs],[len(d['coco']) for d in docs])
    assert np.array_equal(foldp,folds[primary])
    xp=x[primary]
    for key,(n,ordinal) in METHODS.items():
        scores=np.zeros(len(x))
        for j in range(5):
            train=foldp!=j
            coeff=learn(xp[train],y[train],n,ordinal)
            scores[folds==j]=ranking.predict(x[folds==j],coeff)
        yield key,scores,learn(xp,y,n,ordinal)
    # Previous 7-coefficient calibration was estimated on all outputs, including backups.
    xx=scale_score.evidence(docs);yy,_=scale_score.targets(docs,db,groups)
    s=np.zeros(len(x))
    for j in range(5):
        m=folds==j
        s[m]=expit(xx[m]@scale_score.fit(xx[~m],yy[~m]))
    yield 'prev',s,dict(previous=scale_score.fit(xx,yy).tolist())
    yield 'raw',np.array([r['score'] for d in docs for r in d['coco']]),dict(raw=True)

def main(a):
    rec,data=unpack(a.input)
    db,g=ev.ground_truth(a.root/'annotations/train2017.json','val')
    assert rec['split']=='val' and len(data)==len(g)==552 and __debug__
    a.out.mkdir()
    archive={}
    for geom in ranking.GEOM:
        docs,matrix=zip(*(d[geom] for d in data))
        x=np.concatenate(matrix)
        for key,s,params in calibration(docs,x,db,g):
            tag=geom+'_'+key
            export=scale_score.output(a.out/(tag+'.jsonl'),docs,s)
            archive[tag]=dict(export=export,params=params)
    save(a.out/'training.json',dict(input=rec,fit=digest(Path(__file__)),ranking=digest(HERE/'ranking.py'),
       gt=ev.JPG_TRAIN,folds='five by sorted source prefix modulo five',methods=archive))
    print(rec['name'],len(archive),'OK')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','input','out'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
