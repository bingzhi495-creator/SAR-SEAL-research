"""A validation-only, area-conditioned operating rule, kept separate from mask AP."""
from collections import Counter
import numpy as np
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import diagnostics as diag
from diagnostics import ev,group,read,mu,digest,rle,write_new
RES=HERE/'results'
GAMMAS=(0,.5,1.,1.5)
BUDGETS=(.25,.5)
LABELS=['ref','query_size','joint_size']
def annotated(masks):
    # Empty GT remains in the denominator, but cannot define a geometric pair.
    sizes=diag.area(masks)
    regions=diag.pair_index(mu.toBbox(masks)) if masks else np.empty((0,2),int)
    regions=regions[(sizes[regions]>0).all(1)]
    combined,pixels=diag.union(masks)
    return masks,sizes,regions,combined,pixels
def load(a,split):
    db,g=ev.ground_truth(a.root/('test2017.json' if split=='test' else 'train2017.json'),split)
    truth=group(db['annotations'])
    return {i:(annotated([rle(z) for z in truth[i]]),np.array([z['area']>=9216 for z in truth[i]],bool)) for i in g}

def prepare(a,split,key,truth):
    src=a.bank/('pred_'+split)
    rec=read(src/'receipt.json')['systems'][key]
    report=read(RES/('system_test.json' if split=='test' else 'crossval.json'))
    assert rec['jsonl']==report['results'][key]['sha256']
    path=src/(key+'.json')
    assert digest(path)==rec['coco']
    det=group(read(path))
    assert set(det)<=set(truth)
    prepared={}
    for i,(g,large) in truth.items():
        pred=det[i]
        assert len(pred)<=100
        if pred:
            areas=mu.area([v['segmentation'] for v in pred])
            boosts=np.log(np.clip(np.sqrt(areas.astype(float))/32,1,6))
        else:boosts=np.array([])
        prepared[i]=g,large,pred,boosts
    return prepared

def rank(data,gamma):
    # The policy alters the priority for decisions only, not stored AP or the decoded masks.
    events=Counter()
    per={}
    for i,(g,large,pred,boost) in data.items():
        ranked=[dict(t,score=float(t['score']*np.exp(gamma*b))) for t,b in zip(pred,boost)]
        d=diag.match(g,ranked)
        for val,match in zip(d[0],d[-2]):
            if match<0:events[float(val)]+=1
        per[i]=g,d,large
    return events,per

def cutoff(events,n,budget):
    count=0
    for v,f in sorted(events.items(),reverse=True):
        if count+f>n*budget:return float(np.nextafter(v,np.inf))
        count+=f
    return 0.

def metric(per,threshold):
    total=Counter();hits=0;nlarge=0
    for g,d,large in per.values():
        n=int((d[0]>=threshold).sum())
        row=diag.scene(g,d,n,details=False)
        if isinstance(row,tuple):row=row[0]
        total.update(row)
        idx=d[-2][:n]
        hits+=int(large[idx[idx>=0]].sum())
        nlarge+=int(large.sum())
    result=diag.describe(total,threshold)
    result['large_total']=nlarge;result['large_hits']=hits
    result['utility']=.5*result['pd']+.5*(100-result['fg_omission'])
    return result

def run(a):
    val=a.split=='val'
    if not val:
        assert digest(a.plan)==a.pin
        sel=read(a.plan)
        assert sel['source']==digest(Path(__file__))
    truth=load(a,a.split)
    output=dict(source=digest(Path(__file__)),split=a.split,images=len(truth),plan=a.pin,
        rule='score * clip(sqrt(predicted mask area) / 32, 1, 6)^gamma >= threshold; original top 100 only. AP unchanged.',
        objective='Equal weight to instance recall and GT foreground coverage under validation FP/image bound.',
        systems={})
    for key in LABELS:
        d=prepare(a,a.split,key,truth)
        records={}
        for b in BUDGETS:
            trials=[]
            if val:
                for gamma in GAMMAS:
                    events,per=rank(d,gamma)
                    t=cutoff(events,len(truth),b)
                    r=metric(per,t)
                    assert r['fpi']<=b
                    trials.append(dict(gamma=gamma,threshold=t,metrics=r))
                chosen=max(trials,key=lambda v:v['metrics']['utility'])
                records[str(b)]=dict(control=trials[0],chosen=chosen,trials=trials)
            else:
                records[str(b)]={}
                for v in ('control','chosen'):
                    p=sel['systems'][key][str(b)][v]
                    _,per=rank(d,p['gamma'])
                    r=metric(per,p['threshold'])
                    records[str(b)][v]=dict(gamma=p['gamma'],threshold=p['threshold'],metrics=r)
            print(key,b,[(s['gamma'],round(s['metrics']['fpi'],3),s['metrics']['large_hits'],round(s['metrics']['fg_omission'],2),s['metrics']['fn']) for s in [records[str(b)][k] for k in ('control','chosen')]],flush=True)
        output['systems'][key]=records
    write_new(a.out,output,indent=2)
    print('VERIFIED',digest(a.out))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','bank','plan','out'):p.add_argument('--'+k,type=Path,required=k!='plan')
    p.add_argument('--pin')
    p.add_argument('--split',choices=['val','test'],required=True)
    run(p.parse_args())
