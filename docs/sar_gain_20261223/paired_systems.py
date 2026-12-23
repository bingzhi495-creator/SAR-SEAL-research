"""Prespecified secondary comparisons, after all locked primary checks pass.

The historical extended primary was main_certainty. Also measure the identical
main_quality readout, and compare the three current primary systems. No model
selection or prediction changes. Only the aggregate JSON can be shared.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import score_locked as lock
sys.path.insert(0,str(lock.COMMON))
import evaluate as ev
from score_locked import digest,read,check,PRIMARY,DRAWS


def run(a):
    primary=read(a.primary,a.sha)
    systems,pins=lock.locks(a)
    check(primary['pin']==a.pin and primary['seal']==a.seal
          and primary['driver_sha256']==digest(Path(lock.__file__))
          and primary['scoring_sha256']==digest(Path(ev.__file__))
          and primary['split']=='test' and primary['primary']==PRIMARY,'Wrong primary study')
    ref=read(lock.OLD/'results/test_extended.json',lock.HISTORY['extended'][2])
    old=ref['results'][PRIMARY]
    folders={'history':a.work/'official_extended'}
    expected={'history':old}
    for name,category in systems.items():
        folders[category]=a.pred_root/name/'pred'
        rec=primary['checked'][name+'.'+PRIMARY]
        check(rec['sha256']==pins[name][PRIMARY] and rec['independent']['exact_detections_and_order'],
              'Invalid primary qualification')
        expected[category]=rec
    check(set(folders)=={'history','single','own','extended'},'Wrong category coverage')
    jobs=[]
    for category,folder in folders.items():
        path=folder/(PRIMARY+'.jsonl')
        pin=expected[category]['sha256']
        receipt=json.loads((folder/'receipt.json').read_bytes(),object_pairs_hook=lock.unique)
        check(digest(path)==pin==receipt['results'][PRIMARY]['sha256']
              and receipt['results'][PRIMARY]['config']==lock.CONFIG[PRIMARY]
              and receipt['meta']['split']=='test' and not receipt['meta']['oracle'],'Wrong output')
        jobs.append((category,path,pin))
    db,groups=ev.ground_truth(a.root/'annotations/test2017.json','test')
    n=len(set(groups.values()))
    rng=np.random.default_rng(ev.SEED)
    w=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=DRAWS)])
    wp=lock.sha256(w.astype('<i4').tobytes()).hexdigest()
    den=w@np.bincount([groups[t['image_id']] for t in db['annotations']],minlength=n)
    check(wp==primary['weights_sha256']==ref['weights_sha256'] and n==136
          and len(groups)==1962 and den[0]==5922,'Changed groups or draws')
    samples={}
    with ProcessPoolExecutor(2,initializer=ev.initialize,initargs=(db,groups,w,den)) as pool:
        for cat,result,values in pool.map(ev.score,jobs):
            check(result['metrics']==expected[cat]['metrics'] and result['sha256']==expected[cat]['sha256'],
                  'Replayed scores differ')
            samples[cat]=values
    pairs={}
    for y,x in [('extended','history'),('own','single'),('extended','own'),('extended','single')]:
        d=samples[y]-samples[x]
        lo,hi=np.quantile(d[1:],[.025,.975],axis=0)
        pairs[y+'-'+x]={m:dict(delta=float(d[0,j]),lo=float(lo[j]),hi=float(hi[j]))
                        for j,m in enumerate(ev.PAIRED)}
        print(y,x,pairs[y+'-'+x]['AP'],flush=True)
    check(all(digest(p)==h for _,p,h in jobs) and lock.locks(a)==(systems,pins)
          and digest(a.primary)==a.sha,'Changed files')
    summary=dict(split='test',historical_test_reused=True,metric='COCO segm',readout=PRIMARY,
                 reference='history is the earlier RF extension re-read with main_quality',
                 images=1962,annotations=5922,groups=n,draws=DRAWS,weights_sha256=wp,
                 source=digest(Path(__file__)),primary_summary=a.sha,
                 history_sha256=old['sha256'],history_metrics=old['metrics'],paired=pairs)
    with a.out.open('x',encoding='utf8',newline='\n') as f:
        json.dump(summary,f,allow_nan=False,indent=2)
        f.write('\n')
    print('COMPLETED',digest(a.out),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','work','pred-root','plan','sealed','out','primary'):
        p.add_argument('--'+key,type=Path,required=True)
    for key in ('pin','seal','sha'):
        p.add_argument('--'+key,required=True)
    run(p.parse_args())
