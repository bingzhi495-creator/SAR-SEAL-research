"""Secondary paired comparisons of already locked outputs. No re-selection."""
import argparse,json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
import evaluate as ev
R=HERE/'results'

def read(p):return json.loads(p.read_bytes())
def run(a):
    plan=read(R/'plan.json')
    proof=read(R/'test_predictions.json')
    assert ev.digest(R/'plan.json')==proof['pin']
    systems=plan['systems']
    refs={k:read(R/('test_'+k+'.json'))for k in systems}
    gt,g=ev.ground_truth(a.root/'annotations/test2017.json','test')
    n=len(set(g.values()))
    draws=plan['draws']
    rng=np.random.default_rng(ev.SEED)
    w=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=draws)])
    pin=ev.sha256(w.astype('<i4').tobytes()).hexdigest()
    den=w@np.bincount([g[t['image_id']]for t in gt['annotations']],minlength=n)
    pairs=[('own.main_quality','extended.main_certainty'),('own.main','extended.main')]
    for k,s in systems.items():
        assert refs[k]['weights_sha256']==pin
        for l,r in [('coarse_one','main_one'),('main_one','main'),('main',s['primary'])]:
            pairs.append((k+'.'+l,k+'.'+r))
    jobs=[];raw={}
    for key in sorted({s for pair in pairs for s in pair}):
        k,arm=key.split('.')
        row=refs[k]['results'][arm]
        assert row['sha256']==proof['systems'][k]['outputs'][arm]['sha256']
        jobs.append((key,a.work/('official_'+k)/(arm+'.jsonl'),row['sha256']))
    with ProcessPoolExecutor(3,initializer=ev.initialize,initargs=(gt,g,w,den))as pool:
        for key,row,arr in pool.map(ev.score,jobs):
            k,arm=key.split('.')
            assert row['metrics']==refs[k]['results'][arm]['metrics']
            raw[key]=arr
    report=[]
    for l,r in pairs:
        changes=raw[r]-raw[l]
        lo,hi=np.quantile(changes[1:],[.025,.975],axis=0)
        vals={m:dict(delta=float(changes[0,j]),lo=float(lo[j]),hi=float(hi[j]))for j,m in enumerate(ev.PAIRED)}
        print(l,r,vals['AP'])
        report.append(dict(reference=l,candidate=r,paired=vals))
    doc=dict(label='Post-hoc paired differences for frozen outputs. No ranking or model changes.',
        split='test',images=len(g),groups=n,draws=draws,weights_sha256=pin,seal=ev.digest(R/'test_predictions.json'),
        method='95% paired percentile interval by filename prefix. Conditional on fixed predictions.',pairs=report)
    with a.out.open('x',encoding='utf8')as f:json.dump(doc,f,allow_nan=False,indent=2)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for f in ('root','work','out'):p.add_argument('--'+f,type=Path,required=True)
    run(p.parse_args())
