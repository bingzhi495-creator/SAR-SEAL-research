"""Validation-only gate selection and locked historical test replay."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from switch import choose,texture
from assess_runs import R,ev,read,digest,save,summarize,display,args,sources,route,np,audit

def run(a):
    val=a.split=='val'
    if val:assert a.rep==0
    speed,q=audit(a.split)
    assert read(R/'decision.json')['choice']=='half_trim'
    db,_,load,shore,pin=ev.get(a)
    extra,low,rec=sources(a,a.rep,True)
    assert rec['gray']==q['gray']
    grays={r['id']:load(r['id']) for r in db['images']}
    scores={i:texture(g) for i,g in grays.items()}
    obs={}
    for key in ['half_trim','quick']:
        f=a.private/a.split/(key+'.jsonl')
        assert digest(f)==q['hashes'][key]
        raw=ev.document(f)
        obs[key]={i:route.merge(i,b,extra[i],low[i],'extra') for i,b in raw.items()}
    if val:
        opts={'fixed':dict(side='constant',name='half_trim')}
        for frac in (25,50,75):
            threshold=float(np.percentile(list(scores.values()),frac))
            for side in ('quiet','busy'):
                opts[side+str(frac)]=dict(side=side,threshold=threshold)
        ref=read(R/'val.json')['results']['base']
    else:
        src=R/'gate.json'
        assert a.pin==digest(src)
        lock=read(src)
        assert lock['source']==digest(Path(__file__)) and lock['switch']==digest(HERE/'switch.py')
        picked=lock['selected']
        opts={picked:lock['options'][picked]}
    stats={};count={};good=[]
    for k,s in opts.items():
        choice={i:choose(t,s) for i,t in scores.items()}
        count[k]=list(choice.values()).count('quick')
        pred={i:obs[name][i] for i,name in choice.items()}
        m,_=ev.quality(db,pred,grays.get,shore)
        row=summarize(m);stats[k]=row
        print(k,count[k],end=' ');display(k,row)
        if val:
            if k=='fixed':assert row==read(R/'val.json')['results']['half_trim']
            if (row['AP']>=ref['AP']-.35 and row['APl']>=ref['APl']-1 and
                    row['FP']<=ref['FP']*1.05 and row['FN']<=ref['FN']*1.02):good.append(k)
    if val:picked=max(good,key=lambda k:(count[k],stats[k]['AP']))
    save(a.out,dict(split=a.split,rep=a.rep,labels=pin,source=digest(Path(__file__)),switch=digest(HERE/'switch.py'),
         input=digest(R/(a.split+'_pred.json')),gate=a.pin,eligible=good,options=opts,selected=picked,quick=count,results=stats))
    print('selected',picked,flush=True)
if __name__=='__main__':
    cli=args()
    cli.add_argument('--private',type=Path,required=True)
    cli.add_argument('--rep',type=int,default=0)
    cli.add_argument('--pin')
    run(cli.parse_args())
