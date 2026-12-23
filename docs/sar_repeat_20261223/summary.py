"""Summarize matched scoring, keeping seed variation and test resampling separate."""
from pathlib import Path
import argparse,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from records import (tag,own,truth,loadpred,read,digest,save,protocol,paired,evaluate,weights,
                     subgroups,KEYS,D,REF)

def stats(seq):
    if all(x is None for x in seq):return None
    assert all(x is not None and np.isfinite(x) for x in seq)
    return dict(values=seq,mean=float(np.mean(seq)),sd=float(np.std(seq,ddof=1)) if len(seq)>1 else None)

def measures(entries):
    out={k:stats([v[k] for v in entries]) for k in KEYS}
    out['froc']={k:stats([v['froc'][k] for v in entries]) for k in entries[0]['froc']}
    return out

def run(a):
    which=a.test
    d=which if which!='common' else 'scene'
    common=which=='common'
    db=paired(a) if common else truth(a,d)
    boot=weights(db,1500)
    imgs={r['id'] for r in db['images']}
    groups=subgroups(a,d,db)
    target=HERE/'results'
    inputs={};report={};draws={};cache={}
    def method(name,source,view,indices):
        runs=[];samples=[];secs=[];speed=[];est=[];params=None
        extra={k:[] for k in groups}
        for i in indices:
            full=truth(a,source)
            if view=='ours':
                src=target/('ours_'+source+'_'+str(i)+'.json')
                doc=read(src)
                folder,account=own(a,source,i)
                assert doc['run']==account
                if common:doc=doc['paired166']
                obs=loadpred(folder,full,'cal')
                secs.append(account['seconds']);speed.append(account['inference']['fps'])
                params=sum(account['inference']['params'].values())
            elif view=='frozen':
                src=REF/'results'/('test_'+source+'.json')
                folder=a.reference/('test_'+source+'_native')
                assert read(src)['receipts']['native']==read(folder/'receipt.json')
                doc=read(src)['systems']['native_base']
                obs=loadpred(folder,full,'unit_cal')
            else:
                method=view.rstrip('4')
                src=target/(method+'_'+source+'_'+str(i)+'.json')
                rec=read(src)
                folder=a.local/(method+'_'+tag(source,i)+'_test')
                assert read(folder/'receipt.json')==rec['prediction']
                assert rec['budget']['source']==digest(target/('ours_'+source+'_'+str(i)+'.json'))
                assert rec['budget']['actual']<=rec['budget']['target']+.001
                doc=rec['views'][view]
                obs=loadpred(folder,full,view)
                secs.append(rec['budget']['actual']);speed.append(rec['prediction']['fps'][view])
                params=rec['prediction']['parameters']
            inputs[src.name]=digest(src)
            obs={k:obs[k] for k in imgs}
            result,reps=evaluate(db,obs,boot)
            check=not common or view=='ours'
            if check:assert result==doc['metrics']
            runs.append(result);samples.append(reps)
            for k,subset in groups.items():
                scores=evaluate(subset,obs)[0]
                if check:assert doc['subgroups'][k]==scores
                extra[k].append(scores)
        report[name]=dict(n=len(runs),params=params,training_seconds=secs,fps=speed,metrics=measures(runs),
                          subgroups={k:measures(v) for k,v in extra.items()})
        draws[name]=np.array(samples)
        print(which,name,report[name]['metrics']['AP'],flush=True)
    diffs={}
    def compare(name,left,right):
        x,y=draws[left],draws[right]
        if len(y)==1 and right not in ('frozen',):x=x[:1]
        z=x-y
        mean=z.mean(axis=0)
        diffs[name]=dict(direction=[left,right],n=len(z),difference=stats(z[:,0].tolist()),
                         interval95=np.quantile(mean[1:],[.025,.975]).tolist())
        print(name,diffs[name]['difference']['mean'],diffs[name]['interval95'],flush=True)
    method('ours',d,'ours',range(3))
    if common:
        method('overlap','rsdd','ours',range(3))
        compare('held_minus_shared','ours','overlap')
    elif d!='scene':
        method('frozen',d,'frozen',[0])
        compare('supervision','ours','frozen')
    if a.external:
        for key in ['cat','cat4']:
            method(key,d,key,range(3))
        compare('ours_minus_cat4','ours','cat4')
        compare('ours_minus_cat','ours','cat')
        compare('cat4_minus_cat','cat4','cat')
        if common:
            method('overlap_cat4','rsdd','cat4',range(3))
            compare('cat_held_minus_shared','cat4','overlap_cat4')
        if a.supplement:
            for key in ['maskrcnn','maskrcnn4']:
                method(key,d,key,[0])
            compare('ours0_minus_maskrcnn4','ours','maskrcnn4')
    save(a.out,dict(test=which,images=len(imgs),instances=len(db['annotations']),source=digest(Path(__file__)),
        hashes=inputs,protocol=digest(HERE/'PROTOCOL.md'),resampling=dict(groups=boot[1].shape[1],draws=1500,
             unit='image' if d=='ssdd' else 'acquisition',seed=20261223,scope='fixed models; percentile of mean AP difference across matched runs'),
        results=report,contrasts=diffs))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','base','reference','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--test',choices=[*D,'common'],required=True)
    p.add_argument('--external',action='store_true')
    p.add_argument('--supplement',action='store_true')
    run(p.parse_args())
