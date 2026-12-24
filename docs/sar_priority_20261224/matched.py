"""Use true positions for image matching. Threshold curves are diagnostic only."""
from pathlib import Path
from collections import defaultdict
import sys,numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from followup import pinned
from study import read,save,digest,ev,args,RES
from diagnose import _rle
from pycocotools import mask as mu

def collect(path,truth,shore):
    obs=ev.document(path)
    curve=[]
    pairs={}
    for i,rows in obs.items():
        gt=truth[i]
        rows=sorted(rows,key=lambda r:-r['score'])[:100]
        dt=[r['segmentation'] for r in rows]
        mat=mu.iou(dt,gt,[0]*len(gt)) if dt and gt else np.zeros((len(dt),len(gt)))
        used=set()
        for j,overlaps in enumerate(mat):
            best=max(((float(v),t) for t,v in enumerate(overlaps) if v>=.50 and t not in used),default=None)
            s=rows[j]['score']
            if best is not None:
                t=best[1];used.add(t)
                if s>=.30:
                    common=int(mu.area(mu.merge([dt[j],gt[t]],intersect=True)))
                    pairs[(i,t)]=(int(mu.area(gt[t])),int(mu.area(dt[j])),common)
            if i in shore:curve.append((s,int(best is not None)))
    score,hit=np.array(sorted(curve,reverse=True)).T
    end=np.r_[np.diff(score)!=0,True]
    tp=hit.cumsum()[end].astype(int)
    fp=(1-hit).cumsum()[end].astype(int)
    return tp,fp,score[end],pairs

def analyze(a):
    assert a.split=='test' and a.data=='hrs'
    pinned(a.pin)
    db,_,_,shore,pin=ev.get(a)
    truth=defaultdict(list)
    for t in db['annotations']:truth[t['image_id']].append(_rle(t,(800,800)))
    n=sum(len(truth[i]) for i in shore)
    results=[]
    for i in range(3):
        r=read(RES/('second%d.json'%i))
        assert r['split']==pin and r['selection']==a.pin
        cases={};measures={}
        target=n-r['results']['ref']['shore_FN']
        for key in ('ref','extra','overlap','filtered','full','speed','native'):
            path=a.run/('additional%d'%i)/(key+'.jsonl')
            assert digest(path)==r['hashes'][key]
            tp,fp,score,pairs=collect(path,truth,shore)
            j=np.flatnonzero(score>=.30)[-1]
            m=r['results'][key]
            assert (fp[j],n-tp[j])==(m['shore_FP'],m['shore_FN'])
            assert len(pairs)==len(db['annotations'])-m['FN']
            at=np.flatnonzero(tp>=target)[0]
            cases[key]=pairs
            measures[key]=dict(min_fp=int(fp[at]),tp=int(tp[at]),over_target=int(tp[at]-target))
        both=set.intersection(*(set(cases[k]) for k in ('ref','extra','filtered','full','speed')))
        for key,values in cases.items():
            if not both.issubset(values):continue
            g,d,o=np.array([values[j] for j in both]).sum(axis=0)
            measures[key].update(fixed_miss=float(100*(g-o)/g),fixed_spill=float(100*(d-o)/d))
        print(i,len(both),[(k,x['min_fp']) for k,x in measures.items()],flush=True)
        results.append(dict(common=len(both),target=target,metrics=measures))
    save(a.out,dict(selection=a.pin,source=digest(Path(__file__)),inshore_instances=n,results=results))
if __name__=='__main__':
    p=args();p.add_argument('--pin',required=True)
    analyze(p.parse_args())
