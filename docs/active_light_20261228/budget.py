"""Exploratory adaptive two-or-four acquisition. No exposure or image is simulated."""
import numpy as np
from itertools import combinations
from pathlib import Path
import json,argparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from segment import SEEDS,PAIRS,meta
from policy import summarize_train

def evidence(p0,p2,p02):
    """Two observed lamp frames only. No ground truth or other pair can enter."""
    a,b,q=[p.astype(np.float32)/255 for p in (p0,p2,p02)]
    def stats(x):
        flat=x.reshape(len(x),-1)
        blocks=x.reshape(len(x),16,32,16,32).mean((2,4))
        k=int(np.ceil(flat.shape[1]*.01))
        return [flat.mean(1),np.partition(flat,-k,axis=1)[:,-k:].mean(1),blocks.max((1,2))]
    vectors=[]
    for x in [abs(a-b),abs(a-q),abs(b-q),np.minimum(a,b),q*(1-q)]:
        vectors+=stats(x)
    return np.stack(vectors,1).astype('float64')

def features(p):
    return evidence(p[:,0],p[:,2],p[:,5])

def scores(p,y,t,area):
    def one(m):
        u=m>=t
        pp=u.sum((1,2));tp=(u&y).sum((1,2))
        return 2*tp/(pp+y.sum((1,2))).clip(1), (pp>=area).astype(float)
    out={'two':one(p[:,5]),'four':one(np.rint(p[:,4:].mean(1)))}
    for g in combinations(range(4),3):
        pairs=[PAIRS.index(i) for i in combinations(g,2)]
        out[''.join(map(str,g))]=one(np.rint(p[:,pairs].mean(1)))
    return out

def train(z,oof,w):
    t,area,_=summarize_train(z,oof,w)
    positive=z['y'].any((1,2))
    x=features(oof)
    s=scores(oof,z['y'],t,area)
    best=max([k for k in s if k.isdigit()],key=lambda k:np.average(s[k][0][positive],weights=w[positive]))
    delta=np.where(positive,s['four'][0]-s['two'][0],s['two'][1]-s['four'][1])
    def fit(f):
        est=make_pipeline(StandardScaler(),Ridge(alpha=25.))
        est.fit(f,delta,standardscaler__sample_weight=w,ridge__sample_weight=w)
        return est
    return t,area,best,fit(x),fit(x[:,-3:])

def decision(x,reg,small):
    return dict(learned=reg.predict(x),no_disagreement=small.predict(x[:,-3:]),
                variance=x[:,-2],disagreement=x[:,1])

def evaluate(path,seed,z,w,test):
    oof=np.load(path/str(seed)/'oof.npy',mmap_mode='r')
    t,area,best,reg,small=train(z,oof,w)
    raw=np.load(path/str(seed)/'test_predictions.npy',mmap_mode='r')
    ranks=decision(features(raw),reg,small)
    s=scores(raw,test['y'],t,area)
    ranks['oracle']=s['four'][0]-s['two'][0]
    return s,ranks,best

def report(path):
    trainset=dict(np.load(path/'Train.npz'))
    test=dict(np.load(path/'Test.npz'))
    _,_,w=meta(trainset)
    pos=test['y'].any((1,2))
    n=len(pos)
    assert n%2==0 and len(set(test['sig']))==n
    rng=np.random.default_rng(44101)
    # First row = exact released batch. Subsequent rows resample objects and rerank.
    sim=[rng.choice(np.flatnonzero(pos==k),size=(10000,(pos==k).sum()),replace=True)
          for k in [False,True] if (pos==k).any()]
    ix=np.vstack([np.arange(n),np.hstack(sim)])
    pp=pos[ix];ties=rng.random(ix.shape)
    def visit(rank):
        order=np.lexsort((ties,-rank[ix]),axis=1)
        chosen=np.zeros(ix.shape)
        np.put_along_axis(chosen,order[:,:n//2],1.,axis=1)
        assert (chosen.sum(1)==n//2).all()
        return chosen
    seed_records=[]
    fixed_names=[]
    for seed in SEEDS:
        s,ranks,best=evaluate(path,seed,trainset,w,test)
        fixed_names.append(best)
        r={}
        def add(tag,d,a):
            r[tag]=((d*pp).sum(1)/pos.sum(),float(a[0,pos].mean()),int(a[0,~pos].sum()) if tag!='random' else float(a[0,~pos].sum()))
        for tag in ['two','four','fixed_triple']:
            d,a=s[best if tag=='fixed_triple' else tag]
            add(tag,d[ix],a[ix])
        for tag in list(ranks)+['random']:
            v=visit(ranks[tag]) if tag!='random' else .5
            d,a=[s['two'][i][ix]*(1-v)+s['four'][i][ix]*v for i in range(2)]
            add(tag,d,a)
        seed_records.append(r)
    scores_out={};mean={}
    for tag in seed_records[0]:
        arrays=np.array([r[tag][0] for r in seed_records])
        mean[tag]=arrays.mean(0)
        scores_out[tag]=dict(dice=float(mean[tag][0]),per_seed=arrays[:,0].tolist(),
            alarm_recall=float(np.mean([r[tag][1] for r in seed_records])),
            clean_false_alarms=[r[tag][2] for r in seed_records] if (~pos).any() else None)
    diffs={}
    for ref in ['two','random','fixed_triple','variance','no_disagreement','disagreement','four']:
        d=mean['learned']-mean[ref]
        diffs['learned-'+ref]={'delta':float(d[0]),'ci95_reranked':np.quantile(d[1:],[.025,.975]).tolist()}
    return dict(batch=n,revisit=n//2,seed_order=list(SEEDS),triples=fixed_names,
                results=scores_out,paired=diffs)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=report(a.folder)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result['paired'])
