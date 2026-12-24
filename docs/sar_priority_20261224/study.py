"""Stagewise validation on HRSID. The test split is evaluated separately."""
from pathlib import Path
import json,sys,time,hashlib
HERE=Path(__file__).resolve().parent
H=HERE.parent/'sar_hull_20261224'
F=HERE.parent/'sar_efficiency_20261223'
RES=HERE/'results'
sys.path[:0]=[str(HERE),str(H)]
import route
import evaluate_hull as ev
import numpy as np
from evaluate_hull import read,digest,save
sys.path.insert(0,str(HERE))
def args():
    p=ev.parser()
    p.add_argument('--run',type=Path,required=True)
    return p

def primary(a,arm):
    if a.split=='val':
        key,tag=('outline_'+arm,'adapt_diagonal_prev') if arm in ('pair','mono') else ('val_'+arm,'plain_prev')
        folder=key.replace('val_','grid_')
        f=a.old/folder/(tag+'.jsonl')
    else:
        key,tag='test',arm+'_size'
        f=a.old/('test_'+arm)/'size.jsonl'
    assert read(F/'results'/(key+'.json'))['results'][tag]['sha256']==digest(f)
    return ev.document(f)

def sources(a,rep,need):
    old=a.cache/('r'+str(rep))/'hrs_test' if rep else a.cache/('v'+a.split)
    x=read(old/'receipt.json')
    if rep:
        assert digest(old/'receipt.json')==read(H/'results/repeat_hrs.json')['replay'][str(rep)]['prediction']['receipt']
    elif a.split=='val':assert x==read(H/'results/grid.json')['extension']
    else:assert x==read(a.cache/'fused/receipt.json')['extension']
    assert x['sha256']==digest(old/'candidates.jsonl') and x['source']==digest(H/'vessels.py')
    assert x['split']==a.split
    extras={s['image_id']:s['groups']['wide_longmask'] for s in map(json.loads,(old/'candidates.jsonl').read_bytes().splitlines())}
    if not need:return extras,{},None
    folder=a.run/(a.split+str(rep))
    rec=read(folder/'receipt.json')
    assert rec['sha']==digest(folder/'low.jsonl') and rec['source']==digest(HERE/'views.py')
    assert rec['rep']==rep and rec['split']==a.split and rec['images']==x['images'] and rec['gray']==x['gray']
    assert rec['weights']==[x['models'][k] for k in ('wide','longmask')]
    low=dict(map(json.loads,(folder/'low.jsonl').read_bytes().splitlines()))
    assert extras.keys()==low.keys()
    return extras,low,rec

def apply(base,extra,low,load,cfg):
    assert base.keys()==extra.keys()
    return {i:route.finish(route.merge(i,b,extra[i],low.get(i,[]),cfg['route']),load(i) if cfg['shore'] or cfg['complete'] else None,cfg) for i,b in base.items()}

def summarize(q):
    m=q['metrics'];d=q['diagnosis']
    r={k:m[k] for k in ['AP','AP50','AP75','APs','APm','APl','omission','spill','fgIoU']}
    r.update({k:d['all'][k] for k in ['FP','FN','fp_background','fp_localization','fp_duplicate','tp_omission','tp_spill']})
    r.update(large=d['large']['TP'],recoverable=d['large']['low_recoverable'],lost=d['large']['no_match'],
             large_miss=d['large']['gt_omission'],weak=d['weak']['TP'],pd10=m['froc']['0.1'])
    if d['inshore']:
        r.update(shore_FP=d['inshore']['FP'],shore_FN=d['inshore']['FN'],shore_AP=q['by_site']['inshore']['AP'],
                 shore_pd10=q['by_site']['inshore']['froc']['0.1'])
    return r
def display(name,r):
    print(name,' '.join(k+'='+str(round(r[k],3)) for k in ('AP','APl','FP','FN','large','lost','omission','tp_omission','spill','pd10','shore_FP','shore_FN') if k in r),flush=True)

REF=dict(arm='pair',route='ref',shore=None,complete=None)
def pick(stage,stats):
    k0=next(iter(stats))
    baseline=stats[k0]
    def delta(k,m):return stats[k][m]-baseline[m]
    def ok(k):
        d=lambda m:delta(k,m)
        if stage==4:return d('AP')>=-.50 and d('APl')>=-1.
        if d('AP')<-.10:return False
        if stage==1:return d('APl')>0
        if d('APl')<-.5:return False
        if stage==2:return d('FP')<0 and stats[k]['FN']<=baseline['FN']*1.01
        return max(d('omission'),d('tp_omission'))<=.1 and min(d('omission'),d('tp_omission'))<0 and d('spill')<=.50
    def key(k):
        r=stats[k]
        if stage==1:return (r['APl'],r['AP'])
        if stage==2:return (-r['FP'],r['pd10'],r['AP'])
        if stage==3:return (-r['omission']-r['tp_omission'],r['AP75'])
        return (['pair','mono','dual2','native'].index(k),)
    return max([k for k in stats if k!=k0 and ok(k)],key=key,default=k0)

def run(a):
    assert a.data=='hrs' and a.split=='val'
    db,_,gray,_,pin=ev.get(a)
    images={i['id']:gray(i['id']) for i in db['images']}
    extra,low,receipt=sources(a,0,True)
    bases={'pair':primary(a,'pair')}
    stage=a.stage
    prev=read(RES/('s%d.json'%(stage-1))) if stage>1 else None
    config=prev['config'] if prev else REF
    if stage==1:options={'route':route.MODES}
    if stage==2:
        import shore
        options={'shore':[None]+list(shore.MODES)}
    if stage==3:
        import complete
        options={'complete':[None]+list(complete.MODES)}
    if stage==4:options={'arm':['pair','mono','dual2','native']}
    field=next(iter(options));stats={};spec={}
    for value in options[field]:
        key=value or 'previous'
        cfg=dict(config);cfg[field]=value
        if cfg['arm'] not in bases:bases[cfg['arm']]=primary(a,cfg['arm'])
        pred=apply(bases[cfg['arm']],extra,low,images.get,cfg)
        q,_=ev.quality(db,pred,images.get,None)
        stats[key]=summarize(q);spec[key]=cfg
        display(key,stats[key])
        if len(stats)==1:
            if prev:assert stats[key]==prev['results'][prev['selected']]
            else:
                ref=read(H/'results/grid.json')['selected']['metrics']
                assert max(abs(stats[key][k]-ref[k]) for k in ['AP','APl','omission'])<1e-7
    chosen=pick(stage,stats)
    record=dict(labels=pin,source=digest(Path(__file__)),route=digest(HERE/'route.py'),stage=stage,
            inputs=receipt,results=stats,configs=spec,selected=chosen,config=spec[chosen],
            prev=digest(RES/('s%d.json'%(stage-1))) if prev else None)
    if stage in (2,3):record['transform']=digest(HERE/('shore.py' if stage==2 else 'complete.py'))
    save(a.out,record)
    print('Selected',chosen,flush=True)

if __name__=='__main__':
    p=args();p.add_argument('--stage',type=int,choices=[1,2,3,4],required=True)
    run(p.parse_args())
