"""Per-seed fixed-prediction resampling. All seeds get identical draws."""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from followup import pinned
from study import args,RES,read,digest,save,ev
from paired_size import release

def run(a):
    assert a.data=='hrs' and a.split=='test'
    pinned(a.pin)
    r=RES/('second%d.json'%a.rep)
    q=read(r)
    assert q['selection']==a.pin and q['source']==digest(HERE/'replicate.py')
    db,_,_,_,pin=ev.get(a)
    assert pin==q['split']
    group,w,den=ev.weights(db,1500)
    count=np.bincount([group[x['image_id']] for x in db['annotations'] if x['area']>=9216],minlength=w.shape[1])
    assert count.sum()==76 and np.count_nonzero(count)==7
    valid=w@count>0
    remove=np.ones((7,w.shape[1]),dtype=np.int64)
    remove[np.arange(7),np.flatnonzero(count)]=0
    draws=np.vstack([w[valid],remove])
    values={}
    for k in ('ref','full','speed'):
        path=a.run/('additional%d'%a.rep)/(k+'.jsonl')
        assert q['hashes'][k]==digest(path)
        pred=ev.document(path)
        _,ap=ev.evaluate(db,pred,(group,w,den))
        large=release(db,pred,group,draws,count)
        for key,x in [('AP',ap),('APl',large)]:
            assert abs(q['results'][k][key]-x[0])<1e-7
            values[k+'_'+key]=x
        print(k,ap[0],large[0],flush=True)
    with a.out.open('xb') as f:np.savez(f,**values,rep=a.rep,score=digest(r),source=digest(Path(__file__)))
if __name__=='__main__':
    p=args();p.add_argument('--rep',type=int,choices=[0,1,2],required=True);p.add_argument('--pin',required=True)
    run(p.parse_args())
