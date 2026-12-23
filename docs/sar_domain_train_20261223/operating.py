"""Validation F1 operating point, evaluated without changing COCO scores."""
import argparse, sys, json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_transfer_20261223'))
from assess import read, digest, save, predictions, evaluate

def curve(a,split):
    src=a.local/a.domain/(split+'.json')
    db=read(src);db['info']={}
    folder=a.local/(a.domain+'_'+split+'_both')
    record=read(HERE/'results'/((split+'_'+a.domain)+('_multi' if split=='val' else '')+'.json'))
    assert record['inputs']['both']==read(folder/'receipt.json')
    assert digest(src)==read(HERE/'results'/('split_'+a.domain+'.json'))['splits'][split]['sha256']
    system={k:rows for k,_,rows in predictions(folder,db)}['cal']
    def point(t):
        # Transform the cutoff in the original one-to-one matching implementation.
        from external_test import gt_table,instance
        truth=gt_table(db)
        tp=fp=fn=0
        for i,rows in system.items():
            above=[dict(v,score=1.) for v in rows if v['score']>=t]
            _,m,p,n=instance(truth[i],above)
            tp+=len(m);fp+=len(p);fn+=len(n)
        return dict(threshold=t,TP=tp,FP=fp,FN=fn,F1=200*tp/(2*tp+fp+fn),recall=100*tp/(tp+fn),
            precision=100*tp/max(1,tp+fp),false_per_image=fp/len(system))
    ref=point(.30)
    assert all(ref[k]==record['systems']['both']['metrics'][k] for k in ('TP','FP','FN'))
    return ref,point

def main(a):
    base,f=curve(a,'val')
    pts=[f(j/100) for j in range(5,96)]
    best=max(pts,key=lambda p:(p['F1'],-abs(round(100*p['threshold'])-30),p['threshold']))
    original,g=curve(a,'test')
    selected=g(best['threshold'])
    print(a.domain,best,original,selected)
    save(a.out,dict(domain=a.domain,source=digest(Path(__file__)),validation=dict(base=base,best=best,curve=pts),
        test=dict(base=original,selected=selected)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('local','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--domain',choices=['rsdd','ssdd'],required=True)
    main(p.parse_args())
