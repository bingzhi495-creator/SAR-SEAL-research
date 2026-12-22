"""Paired uncertainty for conditional contributions on VAL. Unit = filename prefix."""
import sys,json,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluate as e
from data import save,read,digest
import numpy as np

def run(a):
    gt,groups=e.ground_truth(a.gt,'val')
    main=read(HERE/'results'/'lock_val.json')
    cfg=['spatial_5281','point_5281','spatial_5282','point_5282']
    n=main['groups']
    rng=np.random.default_rng(main['seed'])
    w=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=main['draws'])])
    assert e.sha256(w.astype('<i4').tobytes()).hexdigest()==main['weights_sha256']
    den=w@np.bincount([groups[t['image_id']] for t in gt['annotations']],minlength=n)
    jobs=[]
    expected={}
    for tag in cfg:
        key='lock_val' if tag==cfg[0] else tag
        r=read(HERE/'results'/(key+'.json'))
        assert r['weights_sha256']==main['weights_sha256']
        for head in ('weak_q','weak_one','polygon'):
            idx=tag+'/'+head
            expected[idx]=r['results'][head]
            jobs.append((idx,a.work/key/(head+'.jsonl'),expected[idx]['sha256']))
        for head in ('one','no_native','ref'):assert r['results'][head]['sha256']==main['results'][head]['sha256']
    matrices={}
    with ProcessPoolExecutor(3,initializer=e.initialize,initargs=(gt,groups,w,den)) as pool:
        for idx,item,d in pool.map(e.score,jobs):
            assert item['metrics']==expected[idx]['metrics']
            matrices[idx]=d
    out={}
    for k in ('weak_q','weak_one','polygon'):
        def get(i):return matrices[cfg[i]+'/'+k]
        pairs=[get(0)-get(1),get(2)-get(3)]
        group={}
        for label,matrix in zip(['5281','5282','mean'],[*pairs,(pairs[0]+pairs[1])/2]):
            lo,hi=np.quantile(matrix[1:],[.025,.975],axis=0)
            group[label]={name:dict(delta=float(matrix[0,j]),lo=float(lo[j]),hi=float(hi[j])) for j,name in enumerate(e.PAIRED)}
        out[k]=group
    save(a.out,dict(split='val',groups=n,draws=main['draws'],weights_sha256=main['weights_sha256'],
        description='spatial minus point, AP points. Mean averages two fixed differences, not two prediction files.',
        comparisons=out))
    print(out['weak_q']['mean'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','gt','out'):p.add_argument('--'+k,required=True,type=Path)
    run(p.parse_args())
