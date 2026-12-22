"""Exploratory, paired comparisons between completed validation predictions."""
import argparse,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
import evaluate as ev
import numpy as np
from concurrent.futures import ProcessPoolExecutor

PAIRS=[
    ('cnn_sweep.center','cnn_sweep.box'),
    ('cnn_sweep.box','cnn_sweep.base'),
    ('cnn_sweep.base','cnn_sweep.broad'),
    ('cnn_sweep.broad','cnn_sweep.broad_alt'),
    ('cnn_detail_grid.main_quality','scale_detail.main_quality'),
    ('scale_detail.main_quality','duo_detail.main_quality'),
    ('scale_detail.main_quality','rf_detail.main_quality'),
    ('scale_detail.main_quality','tight_detail.main_quality'),
    ('scale_detail.main_quality','scalezoom_detail.main_quality'),
    ('scale_detail.main_quality','hybrid_detail.main_quality'),
    ('scale_detail.main_quality','hybrid_detail.main_certainty')]
for label,pick in [('scale_detail','main_quality'),('hybrid_detail','main_certainty')]:
    for l,r in [('coarse_one','main_one'),('coarse','main'),('main_one','main'),
                ('main',pick),('coarse',pick),('main_raw',pick)]:
        PAIRS.append((label+'.'+l,label+'.'+r))

def run(a):
    gt,g=ev.ground_truth(a.root/'annotations/train2017.json','val')
    n=len(set(g.values()))
    rng=np.random.default_rng(ev.SEED)
    w=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=1000)])
    den=w@np.bincount([g[t['image_id']] for t in gt['annotations']],minlength=n)
    jobs=[];ref={}
    for key in sorted({k for p in PAIRS for k in p}):
        folder,name=key.split('.')
        path=a.work/folder/(name+'.jsonl')
        r=json.loads((HERE/'results'/(folder+'.json')).read_bytes())
        assert r['split']=='val' and r['images']==552 and r['groups']==n
        ref[key]=r['results'][name]
        jobs.append((key,path,ref[key]['sha256']))
    samples={}
    with ProcessPoolExecutor(2,initializer=ev.initialize,initargs=(gt,g,w,den)) as pool:
        for key,row,z in pool.map(ev.score,jobs):
            assert row['metrics']==ref[key]['metrics'] and row['detections']==ref[key]['detections']
            samples[key]=z
    pairs=[]
    for left,right in PAIRS:
        change=samples[right]-samples[left]
        lo,hi=np.quantile(change[1:],[.025,.975],axis=0)
        effects={k:dict(delta=float(change[0,j]),lo=float(lo[j]),hi=float(hi[j])) for j,k in enumerate(ev.PAIRED)}
        pairs.append(dict(reference=left,candidate=right,paired=effects))
        print(left,right,*[round(v,4)for v in effects['AP'].values()])
    doc=dict(split='val',images=len(g),groups=n,annotations=len(gt['annotations']),draws=1000,seed=ev.SEED,
             method='Shared prefix bootstrap, 95% percentile interval. Fixed outputs, exploratory, no multiplicity correction.',
             prediction_sha256={key:pin for key,_,pin in jobs},pairs=pairs)
    with a.out.open('x',encoding='utf8') as f:json.dump(doc,f,indent=2,allow_nan=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','root','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
