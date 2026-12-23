"""Native-pixel, single-category COCO instance scoring and paired SAR diagnostics."""
from pathlib import Path
from collections import defaultdict
from copy import deepcopy
import json,hashlib,sys,argparse
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rfdetr_prompt_20261222'))
from evaluate import ap_draws
from importlib.metadata import version
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,data):
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
def dataset(local,domain,split):
    folder=local/domain
    path=folder/(('development' if split=='dev' and domain=='ssdd' else split)+'.json')
    db=read(path)
    audit=read(HERE/'results'/('ssdd.json' if domain=='ssdd' else 'rsdd_input.json'))
    pin=(audit['dev'] if split=='dev' and domain=='ssdd' else audit['splits'][split])['sha256']
    assert digest(path)==pin and all(t['id']>0 and not t['iscrowd'] and t['category_id']==1 for t in db['annotations'])
    assert len({r['id'] for r in db['annotations']})==len(db['annotations'])
    assert read(folder/(split+'_images.json'))==db['images']
    db['info']={}
    return db,pin

def predictions(folder,db):
    receipt=read(folder/'receipt.json')
    ids={t['id']:(t['height'],t['width']) for t in db['images']}
    for name,pin in receipt['outputs'].items():
        f=folder/(name+'.jsonl')
        assert digest(f)==pin
        docs=[json.loads(l) for l in f.read_bytes().splitlines()]
        assert len(docs)==len(ids) and {r['image_id'] for r in docs}==ids.keys()
        for d in docs:
            iid=d['image_id']
            r=d['coco']
            assert len(r)<=100 and all(t['image_id']==iid and tuple(t['segmentation']['size'])==ids[iid]
              and 0<=t['score']<=1 and t['category_id']==1 for t in r)
            assert all(x['score']>=y['score'] for x,y in zip(r,r[1:]))
        yield name,pin,{d['image_id']:d['coco'] for d in docs}

def weights(db,draws):
    group={r['id']:str(r.get('acquisition_group',r['id'])) for r in db['images']}
    mapping={k:j for j,k in enumerate(sorted(set(group.values())))}
    g={k:mapping[v] for k,v in group.items()}
    n=len(mapping)
    w=np.vstack([np.ones(n),np.random.default_rng(20261223).multinomial(n,np.ones(n)/n,size=draws)])
    den=w@np.bincount([g[r['image_id']] for r in db['annotations']],minlength=n)
    assert np.all(den>0)
    return g,w,den

def area(masks):
    if not masks:return None,0
    m=mask.merge(masks)
    return m,int(mask.area(m))

def evaluate(db,pred,boot=None):
    ids=sorted(t['id'] for t in db['images'])
    rows=[r for i in ids for r in pred[i]]
    with redirect_stdout(StringIO()):
        gt=COCO();gt.dataset=deepcopy(db);gt.createIndex()
        if rows:dt=gt.loadRes(deepcopy(rows))
        else:
            dt=COCO();dt.dataset=dict(gt.dataset,annotations=[]);dt.createIndex()
        ev=COCOeval(gt,dt,'segm')
        ev.params.imgIds=ids;ev.params.catIds=[1];ev.params.maxDets=[1,10,100]
        ev.evaluate();ev.accumulate();ev.summarize()
    metrics={k:(float(ev.stats[i]*100) if ev.stats[i]>=0 else None)
             for i,k in zip([0,1,2,3,4,5,8],['AP','AP50','AP75','APs','APm','APl','AR100'])}
    parts=[r for r in ev.evalImgs[:len(ids)] if r is not None]
    assert not any(r['gtIgnore'].any() or r['dtIgnore'].any() for r in parts)
    order=np.argsort(-np.concatenate([r['dtScores'] for r in parts]),kind='stable')
    score=np.concatenate([r['dtScores'] for r in parts])[order]
    hit=np.concatenate([r['dtMatches']>0 for r in parts],axis=1)[:,order]
    assert len(rows)==len(score)
    samples=None
    if boot is not None:
        g,w,den=boot
        src=np.concatenate([np.full(len(r['dtScores']),g[r['image_id']],np.int32) for r in parts])[order]
        samples=np.mean([ap_draws(v,src,w,den) for v in hit],axis=0)
        assert abs(samples[0]-metrics['AP'])<1e-8
    tp=int(hit[0,score>=.3].sum());fp=int((score>=.3).sum()-tp);ng=len(db['annotations'])
    if len(score):
        ends=np.r_[np.diff(score)!=0,True]
        t=hit[0].cumsum()[ends];f=(~hit[0]).cumsum()[ends]
        pd={str(c):100*int(t[f<=c*len(ids)].max(initial=0))/ng for c in [.1,.25,.5,1.]}
    else:pd={str(c):0 for c in [.1,.25,.5,1.]}
    gpx=ppx=inter=0
    for i in ids:
        m,a=area([v['segmentation'] for v in gt.imgToAnns[i]])
        z,b=area([v['segmentation'] for v in pred[i] if v['score']>=.30])
        gpx+=a;ppx+=b
        if a and b:inter+=int(mask.area(mask.merge([m,z],intersect=True)))
    metrics.update(images=len(ids),instances=ng,TP=tp,FP=fp,FN=ng-tp,recall=100*tp/ng,
        false_per_image=fp/len(ids),omission=100*(1-inter/gpx),spill=100*(1-inter/ppx) if ppx else None,
        fgIoU=100*inter/(gpx+ppx-inter),froc=pd)
    return metrics,samples

def main(a):
    db,pin=dataset(a.local,a.domain,'dev')
    rec=read(a.folder/'receipt.json')
    assert rec['split']=='dev' and rec['domain']==a.domain
    out={}
    for name,p,d in predictions(a.folder,db):
        stats,_=evaluate(db,d)
        out[name]=stats
        print(name,'%.3f %.2f %.2f'%(stats['AP'],stats['AP50'],stats['AP75']),stats['FP'],stats['FN'],flush=True)
    save(a.out,dict(data=pin,score=digest(Path(__file__)),version=version('pycocotools'),record=rec,results=out))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','folder','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--domain',required=True)
    main(p.parse_args())
