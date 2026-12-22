"""Prespecified matched ablations. Recompute the same prefix bootstrap for the relevant arms."""
from pathlib import Path
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
import evaluate as ev
import numpy as np

COMPARISONS=[
    ('weak_q','ref'),('weak_q','no_native'),('weak_q','no_inverse'),
    ('weak_one','one'),('weak_ref','ref'),('weak_q','weak_ref'),
    ('weak_q','score_only'),('weak_q','f_b'),('b_single','one'),
    ('b_original','ref'),('one','direct'),('one','trio'),('trio','unaligned'),
]
def read(f):return json.loads(f.read_bytes())

def run(a):
    results=read(a.report)
    split=results['split']
    assert ev.digest(a.gt)==results['gt_sha256']
    assert ev.digest(Path(ev.__file__))==results['scoring_sha256']
    gt,groups=ev.ground_truth(a.gt,split)
    n=results['groups']
    rng=np.random.default_rng(results['seed'])
    w=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=results['draws'])])
    assert ev.sha256(w.astype('<i4').tobytes()).hexdigest()==results['weights_sha256']
    den=w@np.bincount([groups[r['image_id']] for r in gt['annotations']],minlength=n)
    jobs=[(k,a.directory/(k+'.jsonl'),results['results'][k]['sha256'])
          for k in sorted(set(sum(COMPARISONS,())))]
    data={}
    with ProcessPoolExecutor(a.workers,initializer=ev.initialize,initargs=(gt,groups,w,den)) as pool:
        for key,row,matrix in pool.map(ev.score,jobs):
            assert row['metrics']==results['results'][key]['metrics']
            data[key]=matrix
    contrasts=[]
    for u,v in COMPARISONS:
        diff=data[u]-data[v]
        lo,hi=np.quantile(diff[1:], [.025,.975],axis=0)
        out={k:dict(delta=float(diff[0,i]),lo=float(lo[i]),hi=float(hi[i])) for i,k in enumerate(ev.PAIRED)}
        if v=='ref':assert out==results['results'][u]['vs_base']
        contrasts.append(dict(arm=u,control=v,paired=out))
    report=dict(split=split,source_sha256=ev.digest(a.report),draws=results['draws'],groups=n,
                weights_sha256=results['weights_sha256'],unit='AP points, paired 95% percentile by scene prefix',
                comparisons=contrasts)
    with a.out.open('x',encoding='utf8') as f:json.dump(report,f,allow_nan=False,indent=2)
    print(split,len(contrasts),'pairs verified')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('gt','directory','report','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--workers',type=int,default=3)
    run(p.parse_args())
