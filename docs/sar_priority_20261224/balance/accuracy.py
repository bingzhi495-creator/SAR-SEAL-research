"""Replay fixed main profiles and fixed scale predictions. Validate before test."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from settings import HERE,STUDY,PROFILES,config,PIN,decide
sys.path.insert(0,str(STUDY))
from study import args,ev,sources,primary,apply,read,digest,save,summarize,RES,F,display
from followup import pinned
OUT=HERE/'results'

def lock():
    t=read(OUT/'time.json');v=read(OUT/'val.json')
    assert t['source']==digest(HERE/'online_cost.py') and t['plan']==digest(F/'results/plan.json')
    assert v['settings']==t['settings']==digest(HERE/'settings.py')
    assert v['source']==digest(Path(__file__))
    choice=decide(v['results'],t['results'])
    return dict(validation=digest(OUT/'val.json'),timing=digest(OUT/'time.json'),selected=choice,
                profiles={k:config(k) for k in PROFILES},previous=PIN)

def run(a):
    assert a.data=='hrs'
    prev=pinned(PIN)
    assert prev['runs']['extra']==config('pair')
    i=a.rep
    val=a.split=='val'
    if val:assert i==0
    else:
        assert digest(OUT/'lock.json')==a.decision and lock()==read(OUT/'lock.json')
    db,_,load,shore,pin=ev.get(a)
    extra,low,meta=sources(a,i,True)
    keys=PROFILES
    if val:
        ref=read(RES/'s1.json')['results']['extra']
    else:
        prior=read(RES/('second%d.json'%i))
        assert prior['selection']==PIN and prior['split']==pin and prior['inputs']==meta
        ref=prior['results']['extra']
    grays={r['id']:load(r['id']) for r in db['images']}
    scores={}
    for k in keys:
        pred=apply(primary(a,k),extra,low,None,config(k))
        if k=='pair' and not val:
            f=a.run/('additional%d'%i)/'extra.jsonl'
            assert digest(f)==prior['hashes']['extra'] and pred==ev.document(f)
            row=ref
        else:
            q,_=ev.quality(db,pred,grays.get,shore)
            row=summarize(q)
        if k=='pair':assert row==ref
        scores[k]=row
        display(k,row)
    save(a.out,dict(source=digest(Path(__file__)),settings=digest(HERE/'settings.py'),split=a.split,labels=pin,
         previous=PIN,rep=i,results=scores,decision=a.decision))
if __name__=='__main__':
    if sys.argv[1:]==['--lock']:
        save(OUT/'lock.json',lock());print(lock()['selected'],digest(OUT/'lock.json'))
    else:
        p=args();p.add_argument('--rep',type=int,choices=[0,1,2],default=0);p.add_argument('--decision')
        run(p.parse_args())
