"""Replay the same large outputs across primary-network variants; ground truth only here."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
PR=HERE.parent/'sar_priority_20261224'
R=HERE/'results'
sys.path[:0]=[str(PR),str(PR/'balance')]
from settings import PIN
from followup import pinned
from study import ev,read,digest,save,summarize,display,args,sources,RES,route
import numpy as np

def audit(split):
    t=read(R/'speed.json');q=read(R/(split+'_pred.json'))
    assert t['source']==digest(HERE/'bench.py') and t['engine']==digest(HERE/'engine.py')
    assert q['source']==digest(HERE/'produce.py') and q['speed']==digest(R/'speed.json')
    assert t['train']==digest(R/'training.json') and q['split']==split
    if split=='test':assert q['decision']==digest(R/'decision.json')
    return t,q

def run(a):
    assert a.data=='hrs'
    stage=a.split
    assert stage=='test' or a.rep==0
    speed,q=audit(stage);pinned(PIN)
    db,_,load,shore,pin=ev.get(a)
    extra,low,record=sources(a,a.rep,True)
    assert record['gray']==q['gray']
    grays={r['id']:load(r['id']) for r in db['images']}
    assert grays.keys()==extra.keys()==low.keys() and len(grays)==q['images']
    stats={};ref=None;check={}
    keys=list(q['hashes']) if not a.keys else a.keys
    if stage=='test':
        assert digest(PR/'balance/results/lock.json')==read(PR/'balance/results/test0.json')['decision']
    for k in keys:
        file=a.private/stage/(k+'.jsonl')
        assert digest(file)==q['hashes'][k]
        obs=ev.document(file)
        if stage=='val':
            if k=='base':ref=obs
            if k=='graph' and ref is not None:
                check=dict(same=sum(ref[i]==obs[i] for i in obs),images=len(obs))
        combined={i:route.merge(i,obs[i],extra[i],low[i],'extra') for i in obs}
        quality,_=ev.quality(db,combined,grays.get,shore)
        stats[k]=summarize(quality);display(k,stats[k])
    if stage=='test':
        r=read(PR/'balance/results'/('test%d.json'%a.rep))
        assert r['labels']==pin and r['decision']==digest(PR/'balance/results/lock.json')
        for base,key in [('base','dual2'),('native','native')]:stats[base]=r['results'][key]
    save(a.out,dict(source=digest(Path(__file__)),labels=pin,predictions=digest(R/(stage+'_pred.json')),
            large_reference=PIN,stage=stage,rep=a.rep,check=check,results=stats))

def decide():
    speed,doc=audit('val')
    q=read(R/'val.json')
    assert q['source']==digest(Path(__file__)) and q['predictions']==digest(R/'val_pred.json')
    scores=q['results'];assert set(scores)==set(speed['results'])==set(doc['hashes'])
    ref=scores['base']
    def passed(r):
        return (r['AP']>=ref['AP']-.35 and r['APl']>=ref['APl']-1 and
                r['FP']<=ref['FP']*1.05 and r['FN']<=ref['FN']*1.02)
    eligible=[k for k,r in scores.items() if passed(r)]
    fastest=lambda ks:max(ks,key=lambda k:speed['results'][k]['fps'])
    selected=fastest(eligible)
    student=max(('dense','partial','dw'),key=lambda k:scores[k]['AP'])
    runs=list(dict.fromkeys([selected,'graph','quick',student]))
    d=dict(validation=digest(R/'val.json'),speed=digest(R/'speed.json'),predict=digest(HERE/'produce.py'),
            source=digest(Path(__file__)),eligible=eligible,choice=selected,student=student,runs=runs)
    save(R/'decision.json',d)
    print(d,digest(R/'decision.json'))
if __name__=='__main__':
    if sys.argv[1:]==['--decide']:decide()
    else:
        cli=args();cli.add_argument('--rep',type=int,default=0,choices=[0,1,2])
        cli.add_argument('--private',type=Path,required=True);cli.add_argument('--keys',nargs='+')
        run(cli.parse_args())
