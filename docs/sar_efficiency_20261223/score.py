"""Post-completion COCO scoring with shared, paired image-prefix weights for every reference."""
import argparse,sys
from pathlib import Path
import numpy as np
import json,hashlib
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'sar_rebuild_20261223'
sys.path[:0]=[str(PRE),str(HERE.parent/'rfdetr_prompt_20261222')]
import evaluate as ev
from data import read,save,digest

def collect(a):
    jobs=[];records={}
    base=read(PRE/'results/system_test.json')
    for name,orig in [('old','query_size'),('joint','joint_size'),('query','query')]:
        path=a.prior/(orig+'.jsonl')
        checked=base['results'][orig]
        assert digest(path)==checked['sha256']
        jobs.append((name,path,checked['sha256']))
    for key in a.profiles:
        p=a.local/('test_'+key)
        rec=read(p/'receipt.json')
        assert rec['name']==key and rec['plan']==a.pin and rec['images']==1962
        records[key]=rec
        for score in ('raw','size'):
            path=p/(score+'.jsonl')
            jobs.append((key+'_'+score,path,rec['outputs'][score]))
    return jobs,records

def run(a):
    assert digest(a.plan)==a.pin and __debug__
    jobs,records=collect(a)
    db,g=ev.ground_truth(a.root/'annotations/test2017.json','test')
    n=len(set(g.values()))
    rng=np.random.default_rng(ev.SEED)
    w=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=a.draws)])
    den=w@np.bincount([g[t['image_id']] for t in db['annotations']],minlength=n)
    with ProcessPoolExecutor(a.workers,initializer=ev.initialize,initargs=(db,g,w,den)) as pool:
        rows=list(pool.map(ev.score,jobs))
    results={k:r for k,r,x in rows}
    draws={k:x for k,r,x in rows}
    for name,orig in [('old','query_size'),('joint','joint_size'),('query','query')]:
        prior=read(PRE/'results/system_test.json')['results'][orig]
        assert abs(results[name]['metrics']['AP']-prior['metrics']['AP'])<1e-9
    for k,d in draws.items():
        comp={}
        for name,ref in draws.items():
            delta=d-ref
            lower,upper=np.quantile(delta[1:],[.025,.975],axis=0)
            comp[name]={tag:dict(delta=float(delta[0,i]),lo=float(lower[i]),hi=float(upper[i]))
                        for i,tag in enumerate(ev.PAIRED)}
        results[k]['paired']=comp
    for name,path,pin in jobs:
        assert digest(path)==pin
        if a.private_coco is not None:
            z=a.private_coco/(name+'.json')
            if not z.exists():
                with z.open('x',encoding='utf8') as f:
                    json.dump([r for d in path.read_bytes().splitlines() for r in json.loads(d)['coco']],f,
                              allow_nan=False,separators=(',',':'))
    out=dict(split='test',images=len(g),annotations=len(db['annotations']),groups=n,ground_truth=ev.JPG_TEST,
        seed=ev.SEED,draws=a.draws,scoring=digest(Path(ev.__file__)),driver=digest(Path(__file__)),
        weights_sha256=hashlib.sha256(w.astype('<i8').tobytes()).hexdigest(),
        source='Historical HRSID JPG. COCO segm AP 0.50:0.95, maxDets 100. Percentile 95% paired intervals, fixed predictions.',
        plan=a.pin,receipts=records,results=results)
    save(a.out,out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','prior','root','out','plan','private_coco'):p.add_argument('--'+k,required=k!='private_coco',type=Path)
    p.add_argument('--pin',required=True)
    p.add_argument('--profiles',nargs='+',required=True)
    p.add_argument('--draws',type=int,default=1000)
    p.add_argument('--workers',type=int,default=3)
    run(p.parse_args())
