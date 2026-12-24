"""Exploratory validation after the failure of quality-only reranking."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from freeze import verify
from study import RES,read,digest,save,apply,primary,sources,summarize,display,pick,ev,args,REF
sys.path.insert(0,str(HERE))
import complete,shore
def run(a):
    assert a.split=='val' and a.data=='hrs'
    lock=verify(RES/'selection.json',a.pin)
    cfg=lock['first_only']['extra']
    db,_,load,_,pin=ev.get(a)
    grays={r['id']:load(r['id']) for r in db['images']}
    extra,low,_=sources(a,0,True)
    bases={'pair':primary(a,'pair')}
    runs=dict(ref=REF,extra=cfg)
    steps={}
    for stage,field,choices,k in [(2,'shore',[None,'global','local','overlap','combined'],'filtered'),
                                (3,'complete',[None]+complete.MODES,'full'),
                                (4,'arm',['pair','mono','dual2','native'],'speed')]:
        stats={};cfgs={}
        for choice in choices:
            c=dict(cfg);c[field]=choice
            if c['arm'] not in bases:bases[c['arm']]=primary(a,c['arm'])
            pred=apply(bases[c['arm']],extra,low,grays.get,c)
            q,_=ev.quality(db,pred,grays.get,None)
            key=choice or 'prior'
            stats[key]=summarize(q);cfgs[key]=c
            display(key,stats[key])
            if stage==2 and choice is None:assert stats[key]==read(RES/'s1.json')['results']['extra']
        chosen=pick(stage,stats)
        print('Selected',chosen,flush=True)
        steps[stage]=dict(results=stats,selected=chosen,configs=cfgs)
        cfg=cfgs[chosen];runs[k]=cfg
    runs.update(native=steps[4]['configs']['native'],overlap=steps[2]['configs']['overlap'])
    assert runs['speed']['arm']=='mono'
    save(a.out,dict(exploratory=True,previous=a.pin,source=digest(Path(__file__)),plan=digest(HERE/'FOLLOWUP.md'),
        steps=steps,labels=pin,runs=runs,timing=['ref','full','speed','native'],geometry='extra'))
def pinned(sha):
    path=RES/'followup.json'
    assert digest(path)==sha
    doc=read(path);verify(RES/'selection.json',doc['previous'])
    assert doc['source']==digest(Path(__file__)) and doc['plan']==digest(HERE/'FOLLOWUP.md')
    return doc
if __name__=='__main__':
    p=args();p.add_argument('--pin',required=True)
    run(p.parse_args())
