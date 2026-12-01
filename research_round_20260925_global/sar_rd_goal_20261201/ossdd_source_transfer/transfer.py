"""Source-only training with a within-acquisition label control for transfer to RD candidates."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
sys.dont_write_bytecode=True

import numpy as np
from sklearn.metrics import roc_curve
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=Path('D:/SAR_PUBLIC_RD_CONTINUATION_20261201')
CACHE=DATA/'ossdd_source_transfer/private'
TARGET=DATA/'subaperture_comparison/private/windows.npz'
sys.path.insert(0,str(ROOT/'gfw_candidate_transfer'))
from source import Net,predict,ranks
sys.path.insert(0,str(ROOT/'subaperture_comparison'))
from fit import metrics

SEEDS=(11,29,47)
MODES=('true','within_acquisition_shuffle','random_initialization')
DAYS=('20200514','20200630')
VIEWS=('prior_stft_power','coherent','noncoherent')


def write(path,value):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8');temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):return json.loads(path.read_text(encoding='utf8'))


def counts(y):return dict(ship=int(y.sum()),weak_background=int((y==0).sum()))


def source_table(path,group_field):
    with np.load(path,allow_pickle=False) as f:
        image,labels,dates,split=[f[k] for k in ('images','labels','dates','split')]
        if group_field not in f.files:raise ValueError('An acquisition identifier is required for the negative control')
        groups=f[group_field].astype(str);tiles=f['tile_ids'].astype(str) if 'tile_ids' in f.files else None
    assert image.dtype==np.float32 and image.shape==(len(labels),1,32,32) and labels.shape==(len(image),)
    assert np.isfinite(image).all() and image.min()>=-1e-6 and image.max()<=1.000001 and set(labels.tolist())<={0,1}
    day=np.array([re.sub(r'[^0-9]','',s)[:8] for s in dates.astype(str)])
    assert all(re.fullmatch(r'20\d{6}',d) and d<'20200101' for d in day)
    split=np.char.lower(split.astype(str))
    train=split=='train';held=np.isin(split,('held','heldout','holdout','validation','val','source_holdout','source_heldout','test'))
    assert np.all(train^held) and train.any() and held.any()
    assert not set(day[train])&set(day[held]) and not set(groups[train])&set(groups[held])
    assert all(len(set(day[groups==g]))==1 for g in np.unique(groups))
    if tiles is not None:
        tiles=np.array([f'{a}|{b}' for a,b in zip(groups,tiles)])
        assert not set(tiles[train])&set(tiles[held])
    assert set(labels[train])=={0,1}
    return ranks(image[:,0]),labels.astype(np.int64),day,train,held,groups,tiles


def duplicate_screen(x,tr):
    fingerprints=np.array([hashlib.sha256(v.tobytes()).hexdigest() for v in x])
    same=np.isin(fingerprints,fingerprints[tr])
    return same,dict(unique_training_rank_windows=len(set(fingerprints[tr])),
        unique_held_rank_windows=len(set(fingerprints[~tr])),held_rows_duplicating_any_training_rank_window=int(same[~tr].sum()),
        constant_train_windows=int((np.ptp(x[tr],axis=(1,2))==0).sum()),constant_held_windows=int((np.ptp(x[~tr],axis=(1,2))==0).sum()))


def threshold(y,p):
    if len(np.unique(y))<2:return None
    fp,tp,cut=roc_curve(y,p,drop_intermediate=False);finite=np.isfinite(cut)&(cut<=1)
    if not finite.any():return None
    return float(np.max(cut[finite & np.isclose(tp-fp,(tp-fp)[finite].max(),atol=1e-12,rtol=0)]))


def assess(y,p,cut):
    a=metrics(y,p);q={k:v for k,v in a.items() if k not in ('ship','explicit_nonship','auroc','average_precision')}
    adjusted=metrics(y,np.where(p>=cut,1.,0.)) if cut is not None else None
    return dict(positive=int(np.sum(y==1)),negative=int(np.sum(y==0)),auroc=a['auroc'],average_precision=a['average_precision'],
        fixed_half=q,source_selected_threshold=cut,source_selected={k:adjusted[k] for k in q} if adjusted else None)


def permutation(y,groups,train):
    rng=np.random.default_rng(104729);out=y.copy();mixed=0
    for group in np.unique(groups[train]):
        ix=np.flatnonzero(train&(groups==group));out[ix]=rng.permutation(y[ix])
        assert y[ix].sum()==out[ix].sum();mixed+=len(np.unique(y[ix]))==2
    return out,int(mixed)


def batches(train,seed):
    rng=np.random.default_rng(seed);ids=np.flatnonzero(train)
    return [(rng.choice(ids,32,replace=True),int(rng.integers(8))) for _ in range(96)]


def fit_model(model,x,y,schedule):
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    model.train()
    for ids,n in schedule:
        ary=np.rot90(x[ids],n%4,axes=(-2,-1));ary=ary[...,::-1] if n>=4 else ary
        values=torch.from_numpy(np.ascontiguousarray(ary)).unsqueeze(1)
        opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(model(values),torch.from_numpy(y[ids]).float())
        loss.backward();opt.step()


def init_digest(net):
    return hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in net.state_dict().values())).hexdigest()


def train_source(src,group_field):
    x,y,date,tr,held,groups,tiles=source_table(src,group_field)
    duplicate,dup_summary=duplicate_screen(x,tr)
    byday={d:dict(split='train' if tr[date==d].all() else 'held',acquisitions=len(np.unique(groups[date==d])),
                  **counts(y[date==d])) for d in np.unique(date)}
    shuffled,mixed=permutation(y,groups,tr);cache=CACHE/'weights';cache.mkdir(parents=True,exist_ok=True)
    pq={k:[] for k in MODES};replay={};seeds_out={};pred={};source_train={};cuts={}
    for seed in SEEDS:
        order=batches(tr,seed);seeds_out[str(seed)]={};initial=[]
        for k in MODES:
            torch.manual_seed(seed);net=Net();initial.append(init_digest(net))
            if k!='random_initialization':fit_model(net,x,y if k=='true' else shuffled,order)
            key=f'{k}_{seed}';torch.save(net.state_dict(),cache/(key+'.pt'))
            source_train[key]=predict(net,x[tr]);cuts[key]=threshold(y[tr],source_train[key])
        assert len(set(initial))==1
        replay[str(seed)]=dict(initial_weights=initial[0],schedule=hashlib.sha256(b''.join(np.r_[i,a].astype('<i8').tobytes() for i,a in order)).hexdigest())
    for k in MODES:cuts[k]=threshold(y[tr],np.mean([source_train[f'{k}_{s}'] for s in SEEDS],axis=0))
    weights={f.name:sha(f) for f in sorted(cache.glob('*.pt'))};assert len(weights)==9
    write(HERE/'training_lock.json',dict(source_sha256=sha(src),seeds=SEEDS,training_rows=int(tr.sum()),
        weight_digests=weights,source_training_thresholds=cuts,held_or_target_scored=False))
    def summarize(p,c):
        return dict(cut=c,training=assess(y[tr],p[tr],c),held=assess(y[held],p[held],c),
            held_dates={d:assess(y[held&(date==d)],p[held&(date==d)],c) for d in np.unique(date[held])})
    for seed in SEEDS:
        for k in MODES:
            key=f'{k}_{seed}';net=Net();net.load_state_dict(torch.load(cache/(key+'.pt'),map_location='cpu',weights_only=True))
            p=np.empty(len(y),dtype=np.float32);p[tr]=source_train[key];p[held]=predict(net,x[held])
            pq[k].append(p);pred[key]=p;seeds_out[str(seed)][k]=summarize(p,cuts[key])
    avg={}
    for k,vs in pq.items():
        p=np.mean(vs,axis=0);cut=cuts[k];avg[k]=summarize(p,cut)
        if dup_summary['held_rows_duplicating_any_training_rank_window']:
            subset=held&~duplicate;avg[k]['held_no_exact_train_duplicates']=assess(y[subset],p[subset],cut)
    np.savez_compressed(CACHE/'source_scores.npz',**pred)
    record=dict(source_file_sha256=sha(src),source_dates=byday,train=counts(y[tr]),held=counts(y[held]),
        dates_train=len(set(date[tr])),dates_held=len(set(date[held])),acquisitions_train=len(set(groups[tr])),acquisitions_held=len(set(groups[held])),
        distinct_tiles_train=len(set(tiles[tr])) if tiles is not None else None,distinct_tiles_held=len(set(tiles[held])) if tiles is not None else None,
        original_group_field=group_field,rank_window_overlap=dup_summary,eligible_mixed_train_acquisitions=mixed,changed_train_labels=int((shuffled[tr]!=y[tr]).sum()),
        seeds=SEEDS,updates=96,batch_size=32,parameters=sum(t.numel() for t in net.parameters()),shared_randomness=replay,
        weight_digests=weights,training_lock_sha256=sha(HERE/'training_lock.json'),per_seed=seeds_out,ensemble=avg,
        source_holdout_used_for_model_choice=False,used_any_target_window_or_label=False)
    assert len(record['weight_digests'])==9
    write(HERE/'source_results.json',record)


def target_table():
    with np.load(TARGET,allow_pickle=False) as f:
        select=np.isin(f['day'],DAYS);days=f['day'][select];y=f['y'][select];original=f['base'][select]
        x={k:ranks(f[k][select]) for k in VIEWS}
        assert all(np.array_equal(x[k],f[k][select]) for k in VIEWS)
    assert [(int(y[days==d].sum()),int((y[days==d]==0).sum())) for d in DAYS]==[(35,24),(69,75)]
    return x,y,days,original


def evaluate_target():
    record=read(HERE/'source_results.json');x,y,days,original=target_table()
    sel={d:days==d for d in DAYS};sel['pooled']=np.ones(len(y),dtype=bool)
    def score(p,c):return {k:assess(y[ix],p[ix],c) for k,ix in sel.items()}
    info={};indiv={};pred={}
    for view in VIEWS:
        info[view]={};indiv[view]={}
        for k in MODES:
            vals=[];byseed={}
            for seed in SEEDS:
                path=CACHE/'weights'/f'{k}_{seed}.pt';assert sha(path)==record['weight_digests'][path.name]
                net=Net();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));p=predict(net,x[view]);vals.append(p)
                pred[f'{view}_{k}_{seed}']=p;byseed[str(seed)]=score(p,record['per_seed'][str(seed)][k]['cut'])
            indiv[view][k]=byseed;info[view][k]=score(np.mean(vals,axis=0),record['ensemble'][k]['cut'])
    np.savez_compressed(CACHE/'target_scores.npz',**pred)
    prior=read(ROOT/'subaperture_comparison/results.json')['ensemble']
    same_cohort={view:{d:prior[view][d if d!='pooled' else 'held_two'] for d in sel} for view in VIEWS}
    write(HERE/'target_results.json',dict(source_commitment=sha(HERE/'source_results.json'),primary_representation=VIEWS[0],
        by_seed=indiv,ensemble=info,constant=score(np.full(len(y),.5),None),original_proposal=score(original,None),
        earlier_in_domain_reference=same_cohort,
        scored_whole_scenes=False,formal_holdout_scored=False,october_data_accessed=False))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('source','target','target-qa'))
    p.add_argument('--source',type=Path);p.add_argument('--group-field',default='acquisitions');a=p.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if a.action=='source':
        if a.source is None:p.error('source NPZ required')
        train_source(a.source,a.group_field)
    elif a.action=='target':evaluate_target()
    else:
        x,y,days,_=target_table();write(HERE/'target_admission.json',dict(primary=VIEWS[0],source_training_started=False,
            admissions={d:dict(ship=int(y[days==d].sum()),explicit_nonship=int((y[days==d]==0).sum())) for d in DAYS},
            matched_views=list(x),canonical_rank_transform_reproduces_all_inputs=True,window_m=640,cell_m=20))


if __name__=='__main__':main()
