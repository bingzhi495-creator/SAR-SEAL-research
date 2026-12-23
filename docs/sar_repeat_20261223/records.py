"""Validated per-run accounting. Keep predictions, model states and raw labels private."""
from pathlib import Path
import sys,argparse,json,math
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'sar_domain_train_20261223'
REF=HERE.parent/'sar_transfer_20261223'
sys.path.insert(0,str(REF))
from assess import read,digest,save,predictions,evaluate,weights,version
from external_test import diagnostics,groups
from collections import Counter
import numpy as np
D=('ssdd','rsdd','scene')
KEYS=('AP','AP50','AP75','APs','APm','APl','AR100','TP','FP','FN','recall','false_per_image','omission','spill','fgIoU')
def tag(d,i):return d+('_r'+str(i) if i else '')
def mainroot(a,d,i):return a.base if i==0 and d!='scene' else a.local
def protocol(d):return (HERE if d=='scene' else OLD)/'results'/('split_'+d+'.json')
def inventory(d):return read(protocol(d))['splits']
def truth(a,d):
    ref=inventory(d)['test']
    path=a.local/d
    assert digest(path/'test.json')==ref['sha256'] and digest(path/'test_images.json')==ref['roster']
    db=read(path/'test.json')
    assert read(path/'test_images.json')==db['images']
    assert len(db['images'])==ref['images'] and len(db['annotations'])==ref['instances']
    assert len({r['id'] for r in db['images']})==len(db['images'])
    assert len({r['id'] for r in db['annotations']})==len(db['annotations'])
    assert all(t['id']>0 and t['category_id']==1 and not t['iscrowd'] and t['area']>0 for t in db['annotations'])
    db['info']={}
    return db

def own(a,d,i):
    info=inventory(d)
    root=mainroot(a,d,i)
    t=tag(d,i)
    folder=root/(t+'_test_both')
    rec=read(folder/'receipt.json')
    canonical=read(OLD/'results'/'test_ssdd.json')['inputs']['both']
    assert rec['domain']==d and rec['profile']=='native' and rec['split']=='test' and rec['variant']=='both'
    assert rec['source']==digest(OLD/'target.py') and rec['loader']==digest(REF/'transfer.py')
    for k in ['params','network','source','loader']:assert rec[k]==canonical[k]
    for k in ['images','jpg','roster']:assert rec[k]==info['test'][k]
    budget=0.;train={}
    for b in ('det','mask'):
        isdet=b=='det'
        folder2=root/('fit_'+t+'_'+b)
        file=folder2/'train.json'
        r=read(file)
        key='elapsed' if isdet else 'seconds'
        n=r['steps']; base=read(OLD/'results'/('fit_'+('ssdd' if d=='ssdd' else 'rsdd')+'_'+b+'.json'))
        assert digest(file)==rec['supplied'][b]['receipt']
        assert r['init']==rec['supplied'][b]['init'] and r['init']==base['init']
        pin=digest(folder2/'ema.pt')
        assert pin==r.get('sha256',r.get('weights'))==rec['supplied'][b]['weights'] and pin!=r['init']
        assert r['seed']==(9201 if isdet else 9513)+i*101
        assert r['source']==digest(OLD/('train_detector.py' if isdet else 'train_mask.py'))
        for k in (['parameters','backbone_unfrozen','rates','side','precision'] if isdet else
                  ['params','trainable','encoder_lr','head_lr','size'])+['sources','init','source','batch','steps','schedule','optimizer','warmup','weight_decay']:
            assert r[k]==base[k],(t,b,k)
        meta=r if isdet else r['samples']
        assert meta.get('train',meta.get('sha256'))==digest(a.local/d/'train.json')==info['train']['sha256']
        assert meta['jpg']==info['train']['jpg'] and meta['skipped_empty']==0 and meta['images']==info['train']['images']
        assert meta.get('boxes',meta.get('positive'))==info['train']['instances']
        trace=r['trace']
        assert trace[0]['step']==1 and trace[-1]['step']==n
        assert all(math.isfinite(z['grad']) and math.isfinite(z['loss']) for z in trace)
        secs=(trace[-1][key]-trace[0][key])*n/(n-1)
        assert secs>0
        budget+=secs
        train[b]=dict(seed=r['seed'],steps=n,batch=r['batch'],seconds=secs,first=trace[0],last=trace[-1],
            init=r['init'],weights=pin,receipt=digest(file),source=r['source'],supervision=info['train']['sha256'],
            train_images=meta['images'],train_instances=info['train']['instances'],train_jpg=meta['jpg'])
    return folder,dict(model='ours',domain=d,run=i,train=train,seconds=budget,inference=rec,record=digest(folder/'receipt.json'))

def partial(db,ids):
    return dict(db,images=[r for r in db['images'] if r['id'] in ids],
                annotations=[r for r in db['annotations'] if r['image_id'] in ids])

def paired(a):
    scene=truth(a,'scene'); original=truth(a,'rsdd')
    ids={r['id'] for r in scene['images'] if r['id']<740}
    left=partial(scene,ids);right=partial(original,ids)
    for k,n in (('images',166),('annotations',193)):
        sort=lambda t:sorted(t[k],key=lambda r:r['id'])
        assert len(left[k])==n and sort(left)==sort(right)
    assert len({r['acquisition_group'] for r in right['images']})==25
    return right

def subgroups(a,d,db):
    return groups(a.reference/('ssdd' if d=='ssdd' else 'rsdd'),d,db)

def loadpred(folder,db,key):
    return next(v for k,_,v in predictions(folder,db) if k==key)

def rawstats(a,d,db,rows,boot):
    metrics,x=evaluate(db,rows,boot)
    errors=diagnostics(db,rows,metrics)
    subsets={k:evaluate(part,rows)[0] for k,part in subgroups(a,d,db).items()}
    for k in ('images','instances','TP','FP','FN'):
        assert sum(v[k] for v in subsets.values())==metrics[k]
    return dict(metrics=metrics,errors=errors,subgroups=subsets),x

def score(a):
    d=a.domain;i=a.run
    folder,meta=own(a,d,i)
    db=truth(a,d)
    pred=loadpred(folder,db,'cal')
    scores,_=rawstats(a,d,db,pred,None)
    if i==0 and d!='scene':
        old=read(OLD/'results'/('test_'+d+'.json'))['systems']['both']
        for k in scores:assert scores[k]==old[k]
    if d!='ssdd':scores['paired166']=rawstats(a,d,paired(a),pred,None)[0]
    print(d,i,'seconds',round(meta['seconds'],2),scores['metrics'],flush=True)
    save(a.out,dict(version=version('pycocotools'),data=digest(protocol(d)),rules=digest(HERE/'PROTOCOL.md'),
        script=digest(Path(__file__)),evaluation=digest(REF/'assess.py'),run=meta,**scores))

def args():
    p=argparse.ArgumentParser()
    for k in ('local','base','reference','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--domain',choices=D,required=True)
    return p
if __name__=='__main__':
    p=args()
    p.add_argument('--run',type=int,choices=[0,1,2],required=True)
    score(p.parse_args())
