"""Replay the exact sampling and orientation digest for each external training job."""
import argparse,sys,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from records import read,digest,save,truth,loadpred,rawstats,weights,inventory,D,tag

def replay(a,k,d):
    root=a.local/(k+'_fit')
    fit=root/'train.json'
    r=read(fit)
    assert 'activation_checkpointing' not in r
    assert digest(HERE/'cat_train.py')==r['source'] and digest(root/'model.pt')==r['weights']
    assert r['train']==digest(a.local/d/'train.json')==inventory(d)['train']['sha256']
    assert r['domain']==d and r['samples']==r['steps']*r['batch'] and len(r['rates'])==r['steps']
    images=read(a.local/d/'train.json')['images']
    n=len(images)
    rng=np.random.default_rng(r['seed'])
    ids=set();order=[];trace=hashlib.sha256()
    for j in range(r['samples']):
        if not order:order=rng.permutation(n).tolist()
        i=images[order.pop()]['id']
        ids.add(i)
        flip=int(rng.integers(4))
        trace.update(np.array([i,flip],'<i8').tobytes())
    assert trace.hexdigest()==r['sampling'] and len(ids)==min(n,r['samples'])
    folder=a.local/(k+'_test')
    rec=read(folder/'receipt.json')
    assert digest(fit)==rec['fit'] and r['weights']==rec['weights'] and rec['seed']==r['seed']
    assert rec['init']==r['init']!=rec['weights'] and rec['source']==digest(HERE/'cat_predict.py')
    assert r['train']==rec['train'] and rec['loader']==r['source']
    for field in ('jpg','roster','images'):assert rec[field]==inventory(d)['test'][field]
    return dict(domain=d,model=r['model'],seed=r['seed'],samples=r['samples'],eligible=n,seen=len(ids),
        seen_pct=100*len(ids)/n,passes=r['samples']/n,steps=r['steps'],equivalent_seconds=r['equivalent_seconds'],
        train_record=digest(fit),trace_verified=True,activation_checkpointing=False)

def main(a):
    audited={}
    for d in D:
        for m in ('maskrcnn','cat'):
            for i in range(1 if m=='maskrcnn' else 3):
                key=m+'_'+tag(d,i)
                doc=read(HERE/'results'/(m+'_'+d+'_'+str(i)+'.json'))
                obs=replay(a,key,d)
                assert obs['train_record']==doc['prediction']['fit'] and obs['samples']==doc['training']['samples']
                audited[key]=obs
    assert sum(r['seen']<r['eligible'] for r in audited.values() if r['model']=='cat')==5
    k='cat_epoch';meta=replay(a,k,'scene')
    assert meta['steps']==1061 and meta['samples']==2122 and meta['seen']==2121 and meta['seed']==9201
    train=read(a.local/'cat_epoch_fit'/'train.json')
    assert train['max_seconds'] is None and train['reason']=='steps' and train['batch']==2
    path=a.local/'cat_epoch_test'
    db=truth(a,'scene');boot=weights(db,1500)
    ours=loadpred(a.local/'scene_test_both',db,'cal')
    ourstats,ourdraws=rawstats(a,'scene',db,ours,boot)
    assert ourstats['metrics']==read(HERE/'results/ours_scene_0.json')['metrics']
    scores={};pairs={}
    for view in ['cat','cat4']:
        tested=loadpred(path,db,view)
        before=loadpred(a.local/'cat_scene_test',db,view)
        base,old=rawstats(a,'scene',db,before,boot)
        assert base==read(HERE/'results/cat_scene_0.json')['views'][view]
        obs,now=rawstats(a,'scene',db,tested,boot)
        scores[view]=obs
        pairs[view]={}
        for name,diff in [('epoch_minus_timed0',now-old),('ours0_minus_epoch',ourdraws-now)]:
            pairs[view][name]=dict(delta=diff[0],interval95=np.quantile(diff[1:],[.025,.975]).tolist())
        print(view,obs['metrics']['AP'],pairs[view],flush=True)
    save(a.out,dict(source=digest(Path(__file__)),plan=digest(HERE/'COVERAGE.md'),timed=audited,
        epoch=meta,receipt=read(path/'receipt.json'),scores=scores,contrasts=pairs,bootstrap=1500,acquisitions=25))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','reference','out'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
