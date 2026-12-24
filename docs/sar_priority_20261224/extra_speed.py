"""Dedicated online measurement of the extra-scale ablation against the previous branch."""
import sys,hashlib,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import predictor as p
import torch,numpy as np
from predictor import read,save,digest,RES,H,F,v,Predictor
def run(a):
    v.deploy.setup()
    q=p.verify(RES/'selection.json',a.pin)
    doc=read(RES/'followup.json')
    assert digest(RES/'followup.json')==a.second and doc['previous']==a.pin
    assert q['first_only']['extra']==doc['runs']['extra']
    first=a.pin
    a.plan=F/'results/plan.json';a.pin=q['plan']
    plan=v.deploy.checks(a)
    run={k:Predictor(a,doc['runs'][k],plan['models']['pair']) for k in ('ref','extra')}
    arc=v.Archive(a.root)
    roster=list(v.roster(a.root,a.work,'val').items())
    idx=np.linspace(0,len(roster)-1,72).astype(int)
    h=hashlib.sha256(idx.astype('<i4').tobytes()).hexdigest()
    assert h==read(RES/'speed.json')['samples']
    t={k:[] for k in run}
    for j,u in enumerate(idx):
        iid,name=roster[u];gray=arc.image(name)
        for k in (['ref','extra'] if j%2==0 else ['extra','ref']):
            torch.cuda.synchronize();a0=time.perf_counter()
            rows=run[k](gray,iid)
            torch.cuda.synchronize();sec=time.perf_counter()-a0
            assert len(rows)<=100 and all(r['image_id']==iid and 0<=r['score']<=1 for r in rows)
            if j>=8:t[k].append(sec)
        if (j+1)%18==0:print(j+1,flush=True)
    arc.close()
    result={k:dict(fps=64/sum(x),params=run[k].params,median_ms=float(1000*np.median(x)),
              p95_ms=float(1000*np.percentile(x,95)),seconds=sum(x)) for k,x in t.items()}
    save(a.out,dict(selection=first,followup=a.second,samples=h,images=64,warmup=8,batch=1,order='alternating',
         source=digest(Path(__file__)),predictor=digest(HERE/'predictor.py'),results=result))
    print(result)
if __name__=='__main__':
    parser=p.parser()
    parser.add_argument('--pin',required=True);parser.add_argument('--second',required=True)
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())
