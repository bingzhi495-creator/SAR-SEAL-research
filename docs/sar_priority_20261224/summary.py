"""Check cached releases and export summary tables with conditional uncertainty."""
import sys,csv
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from study import RES,read,digest,save,args,ev,H
from followup import pinned
from paired_size import release

def stats(v):
    return dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1)) if len(v)>1 else None,n=len(v))

def run(a):
    lock=pinned(a.pin)
    db,_,_,_,pin=ev.get(a)
    metrics={};hist={};deltas={};records=[]
    group,w,_=ev.weights(db,1500)
    count=np.bincount([group[x['image_id']] for x in db['annotations'] if x['area']>=9216],minlength=w.shape[1])
    assert count.sum()==76 and np.count_nonzero(count)==7
    remove=np.ones((7,w.shape[1]),dtype=np.int64)
    remove[np.arange(7),np.flatnonzero(count)]=0
    draws=np.vstack([w[w@count>0],remove])
    for i in range(3):
        f=RES/('second%d.json'%i)
        q=read(f)
        assert q['selection']==a.pin and q['split']==pin and q['source']==digest(HERE/'replicate.py')
        first=RES/('test%d.json'%i)
        assert digest(first)==q['original'] and read(first)['source']==digest(HERE/'score.py')
        for label,report in [('initial',read(first)),('followup',q)]:
            for k,r in report['results'].items():
                arm=label+'_'+k
                hist.setdefault(arm,[]).append(r)
                records.append(dict(series=label,method=k,seed_detector=9201+i*101,seed_mask=9513+i*101,**r))
        with np.load(a.run/('pairs%d.npz'%i)) as p:
            assert int(p['rep'])==i and str(p['score'])==digest(f) and str(p['source'])==digest(HERE/'paired.py')
            path=a.run/('additional%d'%i)/'extra.jsonl'
            assert digest(path)==q['hashes']['extra']
            v=release(db,ev.document(path),group,draws,count)
            assert abs(v[0]-q['results']['extra']['APl'])<1e-7
            for k in ('full','speed','extra'):
                for m in (['APl'] if k=='extra' else ['AP','APl']):
                    z=(v if k=='extra' else p[k+'_'+m])-p['ref_'+m]
                    deltas.setdefault(k+'_'+m,[]).append(z)
    for k,values in hist.items():
        metrics[k]={name:stats([x[name] for x in values]) for name in values[0]}
    intervals={}
    for k,lst in deltas.items():
        z=np.mean(lst,axis=0)
        arm,m=k.split('_')
        assert abs(z[0]-(metrics['followup_'+arm][m]['mean']-metrics['followup_ref'][m]['mean']))<1e-7
        valid=z[1:-7] if m=='APl' else z[1:]
        intervals[k]=dict(delta=float(z[0]),interval95=np.quantile(valid,[.025,.975]).tolist(),valid=len(valid),
             leave_one_source=z[-7:].tolist() if m=='APl' else None)
        print(k,intervals[k],flush=True)
    out=dict(source=digest(Path(__file__)),selection=a.pin,unit='filename prefix',metrics=metrics,intervals=intervals)
    save(a.out,out)
    with (a.export/'runs.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
    with (a.export/'summary.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['method','n']+[k+'_'+s for k in records[0] if k in metrics['followup_ref'] for s in ('mean','sd')])
        for name,r in metrics.items():
            w.writerow([name,r['AP']['n']]+[v[s] for v in r.values() for s in ('mean','sd')])
if __name__=='__main__':
    p=args();p.add_argument('--pin',required=True);p.add_argument('--export',type=Path,required=True)
    run(p.parse_args())
