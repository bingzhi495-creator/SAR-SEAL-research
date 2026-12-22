"""Rebuild selected prediction streams and bootstrap fixed-prediction AP contrasts."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from paired import ap
from rank import m


def rebuild(work,tag,group,arm,base):
    rows=base.copy()
    if group:
        path=work/(group+'_'+tag+'.jsonl')
        with path.open('rb') as f:
            matches=[r for r in map(json.loads,f) if r['name']==arm]
        assert len(matches)==1
        for i,s,rle in matches[0]['edits']:
            d=rows[i].copy()
            if s is not None:
                d['score']=s
            if rle is not None:
                d['segmentation']=rle
            rows[i]=d
    by_image=defaultdict(list)
    for r in rows:
        by_image[r['image_id']].append(r)
    path=work/'checks'/(tag+'_'+group+'_'+arm+'.jsonl')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        for iid,ds in by_image.items():
            f.write(json.dumps(dict(image_id=iid,coco=sorted(ds,key=lambda d:-d['score'])),
                               separators=(',',':'),allow_nan=False)+'\n')
    return path


def verify(a):
    gt,groups=m.ground_truth(a.root,'dev')
    n=len(set(groups.values()))
    rng=np.random.default_rng(20261222)
    weights=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,size=1000)])
    den=weights@np.bincount([groups[r['image_id']] for r in gt['annotations']],minlength=n)
    assert (den>0).all()
    results={}
    for tag in a.tags:
        base=json.loads((a.base if tag=='share' else a.work/(tag+'.json')).read_bytes())
        arms={'base':('', 'base')}
        for item in a.compare:
            group,name=item.split(':')
            arms[name]=(group,name)
        checks={}
        for name,(g,key) in arms.items():
            scores=json.loads((a.work/((g or 'a')+'_'+tag+'.json')).read_bytes())
            metrics=scores['results'][key] if g else scores['base']
            path=rebuild(a.work,tag,g,key,base)
            value=ap(path,gt,groups,weights,den)
            assert np.allclose(value[0],[metrics[k] for k in ['AP','AP50','AP75']],atol=1e-9,rtol=0)
            checks[name]=value
        results[tag]=checks
    output=dict(draws=1000,seed=20261222,groups=n,tags=a.tags,all_matches=True,contrasts={})
    for name in list(checks)[1:]:
        for ref in ('base',*a.control):
            if ref==name:
                continue
            d=np.mean([v[name]-v[ref] for v in results.values()],axis=0)
            row={k:dict(delta=float(d[0,i]),p025=float(np.quantile(d[1:,i],.025)),
                        p975=float(np.quantile(d[1:,i],.975))) for i,k in enumerate(['AP','AP50','AP75'])}
            output['contrasts'][name+' vs '+ref]=row
            print(name,ref,row['AP'],flush=True)
    with a.out.open('x') as f:
        json.dump(output,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['root','work','out']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--base',type=Path)
    p.add_argument('--tags',nargs='+',default=['raw5202','raw5203'])
    p.add_argument('--control',nargs='*',default=[])
    p.add_argument('--compare',nargs='+',required=True)
    verify(p.parse_args())
