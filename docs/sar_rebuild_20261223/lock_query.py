from pathlib import Path
import argparse,itertools,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from query_data import read,digest,save

def lock(a):
    d=read(a.report)
    assert d['images']==552 and d['annotations']==1912 and d['groups']==20 and d['split']=='val'
    t=d['results'];r=read(a.receipt)
    assert r['scores']=={k:v['sha256'] for k,v in t.items()} and len(t)==60
    assert r['source']==digest(HERE/'query_masks.py') and r['baseline_equal']
    assert r['training']==digest(HERE/'results/training.json')
    assert abs(t['ref']['metrics']['AP']-63.63815190104079)<1e-9
    ap=lambda k:t[k]['metrics']['AP']
    cand=[];effects={}
    for alpha in (25,60):
        estimates={}
        for arm in ('00','10','01','11'):
            prefix='q%s_%d_'%(arm,alpha)
            y=np.array([ap(prefix+'s'+str(s)) for s in (9101,9102,9103)])
            estimates[arm]=y
            z=ap(prefix+'b1_x1')
            cand.append(dict(arm=arm,alpha=alpha,mean=y.mean(),sample_sd=y.std(ddof=1),
                values=y.tolist(),ensemble=z,delta=z-ap('ref'),relative_pct=100*(z/ap('ref')-1)))
        c,a1,b,both=[estimates[k] for k in ('00','10','01','11')]
        def summary(y):return dict(values=y.tolist(),mean=y.mean(),sd=y.std(ddof=1))
        effects[str(alpha)]=dict(A=summary((a1+both-b-c)/2),B=summary((b+both-a1-c)/2),
            AB=summary(both-a1-b+c),both_vs_control=summary(both-c))
    sel=min(cand,key=lambda t:(-t['ensemble'],t['arm'].count('1'),t['alpha'],t['arm']))
    out=dict(arm=sel['arm'],alpha=sel['alpha'],selection='validation ensemble AP with boundary and backups enabled',
        best=sel,ref=ap('ref'),arms=cand,paired_effects=effects,report=digest(a.report),
        receipt=digest(a.receipt),training=r['training'],mask_program=r['source'],
        selector=digest(Path(__file__)),locked_arms=sorted(set([sel['arm'],'11'])))
    save(a.out,out)
    print(sel,digest(a.out))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['report','receipt','out']:p.add_argument('--'+k,type=Path,required=True)
    lock(p.parse_args())
