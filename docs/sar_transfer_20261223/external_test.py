"""Compare fixed HRSID transfer with development-selected inference. No selection on test."""
from pathlib import Path
import sys,argparse
from collections import defaultdict,Counter
import numpy as np
from pycocotools import mask
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from assess import read,digest,save,dataset,evaluate,predictions,weights,version
from fusion import fuse
from scipy.stats import rankdata
from pycocotools import mask as mu

def data(local,domain,profiles=('native','pair')):
    plan=HERE/'results'/('lock_'+domain+'.json')
    spec=read(plan)
    db,truth=dataset(local,domain,'test')
    assert all(digest(HERE/k)==s for k,s in spec['sources'].items())
    recs={};methods={}
    for profile in ['cat',*profiles]:
        folder=local/('test_'+domain+'_'+profile)
        rec=read(folder/'receipt.json')
        assert rec['roster']==spec['roster'][domain] and rec['domain']==domain and rec['images']==len(db['images'])
        assert rec['profile']==profile
        recs[profile]=rec
        rows={k:d for k,pin,d in predictions(folder,db)}
        if profile=='cat':
            assert rec['outputs']['cat']==spec['cat']
            methods['cat']=rows['cat']
            continue
        assert rec['jpg']==recs['cat']['jpg'] and rec['locked']==digest(plan)
        assert set(rows)=={k+'_'+p for k in spec['runs'][domain][profile] for p in ['cal','raw']}
        selection=spec['selection'][profile]
        methods[profile+'_base']=rows['unit_cal']
        views=selection['views']
        if selection['combine'] is None:methods[profile+'_adapt']=rows[views[0]]
        else:
            methods[profile+'_adapt']={i:fuse([rows[k][i] for k in views],views,selection['combine']) for i in rows['unit_cal']}
        if domain=='ssdd' and profile=='pair':
            methods['pair_unit_raw']=rows['unit_raw']
            methods['pair_smallcon_cal']=rows['smallcon_cal']
    return db,truth,recs,methods

def groups(folder,domain,db):
    keys={}
    if domain=='ssdd':
        for s in ['inshore','offshore']:
            source=folder/('test_'+s+'.json')
            assert digest(source)==read(HERE/'results/ssdd.json')['splits']['test_'+s]['sha256']
            keys[s]=set(r['file_name'] for r in read(source)['images'])
    else:
        for s in ('GF-3','TerraSAR-X'):keys[s]={r['file_name'] for r in db['images'] if r['sensor']==s}
    assert sum(map(len,keys.values()))==len(db['images']) and len(set.union(*keys.values()))==len(db['images'])
    tables={}
    for key,names in keys.items():
        images=[r for r in db['images'] if r['file_name'] in names]
        ids={r['id'] for r in images}
        tables[key]=dict(db,images=images,annotations=[r for r in db['annotations'] if r['image_id'] in ids])
    return tables

def gt_table(db):
    sizes={r['id']:(r['height'],r['width']) for r in db['images']}
    out={i:[] for i in sizes}
    for t in db['annotations']:
        i=t['image_id']
        out[i].append(mu.merge(mu.frPyObjects(t['segmentation'],*sizes[i])))
    return out

def instance(g,rows):
    pred=[r['segmentation'] for r in rows if r['score']>=.3]
    iou=mu.iou(pred,g,[0]*len(g)) if g and pred else np.zeros((len(pred),len(g)))
    used=set();match={};missed=[];fp=[]
    for j,row in enumerate(iou):
        ids=[(ov,k) for k,ov in enumerate(row) if ov>=.50 and k not in used]
        if ids:
            _,k=max(ids);match[j]=k;used.add(k)
        else:fp.append(j)
    missed=[k for k in range(len(g)) if k not in used]
    return pred,match,fp,missed

def diagnostics(db,d,expected=None):
    gt=gt_table(db)
    counter=Counter()
    for i,truth in gt.items():
        pred,matched,fp,fn=instance(truth,d[i])
        counter.update(TP=len(matched),FP=len(fp),FN=len(fn))
        iou=mu.iou([r['segmentation'] for r in d[i]],truth,[0]*len(truth)) if truth and d[i] else np.zeros((len(d[i]),len(truth)))
        for p,g in matched.items():
            counter.update(gt_pixels=int(mu.area(truth[g])),pred_pixels=int(mu.area(pred[p])),
                           overlap=int(mu.area(mu.merge([pred[p],truth[g]],intersect=True))))
        for k in fn:
            reason=('unsupported' if not np.any(iou[:,k]>=.5) else
                    'score_only' if not np.any(iou[:len(pred),k]>=.5) else 'competing')
            counter[reason]+=1
        for j in fp:
            if np.any(iou[j]>=.5):counter['duplicate']+=1
            elif np.any(iou[j]>0):counter['localization']+=1
            else:counter['background']+=1
    assert counter['FN']==counter['unsupported']+counter['score_only']+counter['competing']
    assert counter['FP']==counter['duplicate']+counter['localization']+counter['background']
    if expected:
        assert all(expected[k]==counter[k] for k in ('TP','FP','FN'))
    return dict(counter,matched_missing=100*(1-counter['overlap']/counter['gt_pixels']) if counter['gt_pixels'] else None)

def main(a):
    db,pin,recs,systems=data(a.local,a.domain)
    subsets=groups(a.local/a.domain,a.domain,db)
    boot=weights(db,1500)
    result={};draws={}
    for name,d in systems.items():
        obs,draws[name]=evaluate(db,d,boot)
        detail=diagnostics(db,d,obs)
        by={k:evaluate(sub,d)[0] for k,sub in subsets.items()}
        for key in ['images','instances','TP','FP','FN']:
            assert sum(t[key] for t in by.values())==obs[key]
        result[name]=dict(metrics=obs,errors=detail,subgroups=by)
        print(name,'AP %.3f, AP50 %.3f, AP75 %.3f'%(obs['AP'],obs['AP50'],obs['AP75']),obs['FP'],obs['FN'],flush=True)
    for name,x in draws.items():
        comp={}
        for tag,y in draws.items():
            vals=x-y
            lo,hi=np.quantile(vals[1:],[.025,.975])
            comp[tag]=dict(delta=vals[0],low=lo,high=hi)
        result[name]['paired']=comp
    save(a.out,dict(domain=a.domain,truth=pin,plan=digest(HERE/'results'/('lock_'+a.domain+'.json')),
        group_count=boot[1].shape[1],group_type='image' if a.domain=='ssdd' else 'acquisition prefix',
        bootstrap=1500,seed=20261223,limits='Paired 95% percentile AP intervals for fixed predictions; training and model search excluded.',
        source=digest(Path(__file__)),version=version('pycocotools'),receipts=recs,systems=result))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--domain',choices=['ssdd','rsdd'],required=True)
    for k in ('out','local'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
