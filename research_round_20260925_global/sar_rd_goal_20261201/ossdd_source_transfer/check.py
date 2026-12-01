"""Recalculate the working points and tie-aware ranks using sealed source and target predictions."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.stats import rankdata
from transfer import (CACHE,DATA,DAYS,HERE,MODES,SEEDS,VIEWS,Net,batches,fit_model,permutation,
                      predict,read,sha,source_table,target_table,threshold,write,duplicate_screen)


def check_metrics(y,p,r,cut):
    n=int(y.sum());m=len(y)-n;assert (r['positive'],r['negative'])==(n,m)
    if n and m:
        auc=(rankdata(p)[y==1].sum()-n*(n+1)/2)/(n*m)
        ix=np.argsort(-p,kind='stable');ends=np.r_[np.where(np.diff(p[ix])!=0)[0],len(ix)-1];pos=np.cumsum(y[ix])[ends]
        ap=(np.diff(np.r_[0,pos])*pos/(ends+1)).sum()/n
        assert abs(r['auroc']-auc)<1e-12 and abs(r['average_precision']-ap)<1e-12
    else:assert r['auroc'] is None and r['average_precision'] is None
    for key,c in [('fixed_half',.5),('source_selected',cut)]:
        if c is None:assert r[key] is None;continue
        cls=p>=c;b=r[key]
        assert b['tp']==int(y[cls].sum()) and b['fp']==int((1-y[cls]).sum())
        assert b['fn']==int(y[~cls].sum()) and b['tn']==int((1-y[~cls]).sum())


def selftest():
    (DATA/'ossdd_source_transfer').mkdir(exist_ok=True);rng=np.random.default_rng(9)
    with TemporaryDirectory(dir=DATA/'ossdd_source_transfer') as path:
        p=Path(path)/'fixture.npz';n=24
        d=np.repeat(['20160103','20160408','20160608'],8);split=np.where(d<'20160608','train','held')
        np.savez(p,images=rng.random((n,1,32,32),dtype='f4'),labels=np.tile([0,1],12).astype('u1'),dates=d,acquisitions=d,split=split)
        x,y,_,tr,held,g,_=source_table(p,'acquisitions');shuf,mixed=permutation(y,g,tr)
        assert tr.sum()==16 and held.sum()==8 and mixed==2 and np.any(shuf!=y)
        batch=batches(tr,11)[:2];net=Net();fit_model(net,x,y,batch);v=predict(net,x);assert np.isfinite(v).all() and 0<=threshold(y[tr],v[tr])<=1


def verify(src,group):
    x,y,days,tr,held,g,_=source_table(src,group);a=read(HERE/'source_results.json');b=read(HERE/'target_results.json')
    duplicate,check=duplicate_screen(x,tr);assert check==a['rank_window_overlap']
    assert sha(src)==a['source_file_sha256'] and sha(HERE/'source_results.json')==b['source_commitment']
    assert a['training_lock_sha256']==sha(HERE/'training_lock.json')
    source_rows=0;target_rows=0;replayed=0
    def source(group,p):
        nonlocal source_rows
        train_y=y[tr];train_p=p[tr];options=np.unique(train_p)
        # Evaluate every distinct in-sample score, tie-breaking by the largest threshold as registered.
        ba=np.array([.5*((train_p[train_y==1]>=v).mean()+(train_p[train_y==0]<v).mean()) for v in options])
        c=float(max(options[np.isclose(ba,ba.max(),atol=1e-12,rtol=0)]));assert group['cut']==c
        for name,idx in [('training',tr),('held',held)]:check_metrics(y[idx],p[idx],group[name],c);source_rows+=1
        for d,v in group['held_dates'].items():
            idx=held&(days==d);check_metrics(y[idx],p[idx],v,c);source_rows+=1
        if 'held_no_exact_train_duplicates' in group:
            idx=held&~duplicate;check_metrics(y[idx],p[idx],group['held_no_exact_train_duplicates'],c);source_rows+=1
    with np.load(CACHE/'source_scores.npz',allow_pickle=False) as values:
        for k in MODES:
            rows=[]
            for seed in SEEDS:
                v=values[f'{k}_{seed}'];source(a['per_seed'][str(seed)][k],v);rows.append(v)
                model=Net();file=CACHE/'weights'/f'{k}_{seed}.pt';assert sha(file)==a['weight_digests'][file.name]
                model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
                assert np.array_equal(predict(model,x[tr]),v[tr]) and np.array_equal(predict(model,x[held]),v[held]);replayed+=1
            source(a['ensemble'][k],np.mean(rows,axis=0))
    _,ty,td,orig=target_table();masks={d:td==d for d in DAYS};masks['pooled']=np.ones(len(td),dtype=bool)
    def target(group,values,cut):
        nonlocal target_rows
        for d,mask in masks.items():check_metrics(ty[mask],values[mask],group[d],cut);target_rows+=1
    with np.load(CACHE/'target_scores.npz',allow_pickle=False) as values:
        for w in VIEWS:
            for k in MODES:
                rows=[]
                for seed in SEEDS:
                    v=values[f'{w}_{k}_{seed}'];rows.append(v);target(b['by_seed'][w][k][str(seed)],v,a['per_seed'][str(seed)][k]['cut'])
                target(b['ensemble'][w][k],np.mean(rows,axis=0),a['ensemble'][k]['cut'])
    target(b['original_proposal'],orig,None);target(b['constant'],np.full(len(td),.5),None)
    write(HERE/'verification.json',dict(source_result_rows=source_rows,target_result_rows=target_rows,
        full_source_prediction_vectors_reproduced_exactly=replayed,source_thresholds_and_scope_reproduced=True,
        unique_target_candidates=len(ty),rank_ties_and_confusion_independently_recalculated=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('selftest','verify'));p.add_argument('--source',type=Path)
    p.add_argument('--group-field',default='acquisitions');arg=p.parse_args();torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if arg.action=='selftest':selftest()
    else:verify(arg.source,arg.group_field)
