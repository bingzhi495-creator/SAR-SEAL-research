"""Verify the two completed public recipes, replay metrics and compare on SSDD."""
from pathlib import Path
import sys,math
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate_hull import read,save,digest,get,quality,parser,document,weights
from assess import predictions

def audit(a,k):
    fit=a.cache/(k+'_fit');test=a.cache/(k+'_test')
    train=read(fit/'train.json')
    record=read(test/'receipt.json')
    meta=read(HERE.parent/'sar_domain_train_20261223/results/split_ssdd.json')['splits']
    assert record['fit']==digest(fit/'train.json')
    assert record['roster']==meta['test']['roster'] and record['jpg']==meta['test']['jpg']
    assert record['images']==232
    dacf=k=='dacf'
    if dacf:
        protocol=train['protocol']
        origin=protocol['origin']
        assert origin==record['origin'] and protocol['training']==meta['train'] and protocol['validation']==meta['val']
        assert protocol['epochs']==12 and protocol['batch']==4 and train['steps']==2232
        assert origin['source']==digest(HERE/'baselines/dacf.py')
        assert origin['upstream']=='23e3015ee26a4a1e885528dcceb08b216809d3e9'
        best=train['best_epoch']
        assert best==record['best_epoch']
        assert train['weights']==record['weights']==digest(fit/'model.pt')
        params=origin['params']
    else:
        assert train['source']==record['source']==digest(HERE/'alternative/lfg.py')
        assert train['revision']=='8c6344b23a5c2a72ae7bb6a95f954645db154533'
        assert train['steps']==4452 and train['batch']==2 and train['epochs']==12
        best=train['best']['epoch']
        assert best==record['epoch']
        assert train['best']['weights']==record['weights']==digest(fit/train['best']['file'])
        params=train['parameters']
    assert len(train['history'])==12
    seq=[]
    for i,epoch in enumerate(train['history'],1):
        assert i==epoch['epoch']
        if dacf:assert epoch['steps']==186 and epoch['samples']==742
        val=epoch['val' if dacf else 'metrics']
        loss=epoch['mean_loss' if dacf else 'loss']
        assert math.isfinite(loss) and 0<=val['AP']<=100
        seq.append(dict(epoch=i,val_AP=val['AP'],val_AP75=val['AP75'],loss=loss,
            train_seconds=epoch['train_s' if dacf else 'training_seconds'],
            val_seconds=epoch['val_s' if dacf else 'validation_seconds']))
    assert best==max(seq,key=lambda r:r['val_AP'])['epoch']
    assert set(record['outputs'])=={k,k+'4'}
    return dict(receipt=record,schedule=seq,parameters=params,steps=train['steps'],best_epoch=best,seconds=train['seconds'])

def run(a):
    assert a.data=='ssdd' and a.split=='test'
    db,base,load,shore,label=get(a)
    locked=read(HERE/'results/lock.json')['ssdd_selected']
    chosen=a.cache/('stest/'+locked+'.jsonl')
    ours=read(HERE/'results/ssdd_test.json')
    assert digest(chosen)==ours['hashes'][locked]
    boot=weights(db,1500)
    result,reference=quality(db,document(chosen),load,shore,boot)
    assert result==ours['results'][locked]
    record=audit(a,a.model)
    scores={};pairs={}
    for name,pin,rows in predictions(a.cache/(a.model+'_test'),db):
        assert pin==record['receipt']['outputs'][name]
        computed,rep=quality(db,rows,load,shore,boot)
        if a.model=='dacf':assert computed['metrics']==read(a.cache/'dacf_test/score.json')['views'][name]
        scores[name]=computed
        delta=reference-rep
        pairs[name]=dict(ours_minus_other=float(delta[0]),interval95=np.quantile(delta[1:],[.025,.975]).tolist())
        print(name,computed['metrics']['AP'],pairs[name],flush=True)
    save(a.out,dict(**record,scores=scores,paired=pairs,labels=label,scorer=digest(Path(__file__)),
        comparison=locked,draws=1500,our_results=digest(HERE/'results/ssdd_test.json')))
if __name__=='__main__':
    p=parser()
    p.add_argument('--model',choices=['dacf','lfg'],required=True)
    run(p.parse_args())
