"""Evaluate all locked variants in a single seed, with paired prediction checks."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from freeze import verify
from study import read,digest,save,sources,primary,apply,args,ev,RES,H,display,summarize
import numpy as np

def score(a):
    assert a.split=='test' and a.data=='hrs'
    lock=verify(RES/'selection.json',a.pin)
    assert lock['prior']==digest(H/'results/repeat_hrs.json')
    ref=read(H/'results/repeat_hrs.json')
    i=a.rep
    cfgs=dict(lock['runs'])
    if i==0:cfgs.update(lock['first_only'])
    ext,lo,meta=sources(a,i,i==0)
    main={key:primary(a,key) for key in set(c['arm'] for c in cfgs.values())}
    prev=(a.cache/('r%d'%i)/'hrs_test' if i else a.cache/'fused')/'chosen.jsonl'
    assert digest(prev)==ref['hashes']['%d_chosen'%i]
    assert apply(main['pair'],ext,lo,None,cfgs['ref'])==ev.document(prev)
    db,_,load,shore,pin=ev.get(a)
    gray={r['id']:load(r['id']) for r in db['images']}
    assert len(gray)==1962
    hashes={};results={}
    folder=a.run/('out%d'%i);folder.mkdir()
    for k,cfg in cfgs.items():
        obs=apply(main[cfg['arm']],ext,lo,gray.get,cfg)
        f=folder/(k+'.jsonl')
        with f.open('x') as wr:
            for iid,lines in obs.items():
                wr.write(json.dumps(dict(image_id=iid,coco=lines),allow_nan=False,separators=(',',':'))+'\n')
        hashes[k]=digest(f)
        assert ev.document(f)==obs
        q,_=ev.quality(db,obs,gray.get,shore)
        r=summarize(q)
        display(k,r)
        if k=='ref':
            for field,value in r.items():
                compare=ref['results']['chosen'].get(field)
                if compare:assert abs(value-compare['values'][i])<1e-7,(field,value,compare)
        results[k]=r
    save(a.out,dict(source=digest(Path(__file__)),selection=a.pin,rep=i,ground_truth=pin,
         inputs=meta,hashes=hashes,results=results))
if __name__=='__main__':
    p=args();p.add_argument('--rep',type=int,choices=[0,1,2],required=True);p.add_argument('--pin',required=True)
    score(p.parse_args())
