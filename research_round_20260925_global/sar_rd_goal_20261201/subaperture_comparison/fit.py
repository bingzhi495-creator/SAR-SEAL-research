"""Train matched small classifiers on the first three acquisition dates, then score the last two."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score,roc_auc_score
import torch
from torch import nn

from admit import CACHE,DAYS,HERE,PRIOR,write
sys.path.insert(0,str(PRIOR))
from source import Net,ranks,predict
from target import Grid,window

MODES=('coherent','noncoherent','prior_stft_power')
SEEDS=(11,29,47)


def load_windows():
    rows=json.loads((CACHE/'selection.json').read_text()); old={}
    views={k:[] for k in MODES}; good=[];excluded=Counter()
    for day in DAYS:
        with np.load(PRIOR/'private'/(day+'.npz'),allow_pickle=False) as f:
            old[day]={k:f[k] for k in ('rd','y','base')}
    for r in rows:
        day=r['day'];j=r['old_row']
        assert old[day]['y'][j]==r['label'] and old[day]['base'][j]==r['base']
        support=Grid(Path(r['xml'])).grid(r['x'],r['y']);assert support is not None
        with np.load(CACHE/'views'/(r['key']+'.npz'),allow_pickle=False) as d:
            a,b=[window(d[k],support) for k in MODES[:2]]
        if a is None or b is None:
            excluded[day]+=1;continue
        views[MODES[0]].append(ranks(a));views[MODES[1]].append(ranks(b));views[MODES[2]].append(old[day]['rd'][j]);good.append(r)
    x={k:np.stack(v) for k,v in views.items()}
    y=np.array([r['label'] for r in good]);days=np.array([r['day'] for r in good]);base=np.array([r['base'] for r in good]);world=np.array([r['world'] for r in good]);
    train=np.isin(days,DAYS[:3]);dist=cKDTree(world[train]).query(world)[0]
    np.savez_compressed(CACHE/'windows.npz',y=y,day=days,base=base,nearest_training_m=dist,**x)
    return x,y,days,base,dist,dict(excluded)


def schedule(y,indices,seed):
    rng=np.random.default_rng(seed)
    pools=[indices[y[indices]==s] for s in (0,1)];out=[]
    for _ in range(96):
        sample=rng.permutation(np.r_[rng.choice(pools[0],16),rng.choice(pools[1],16)])
        out.append((sample,int(rng.integers(8))))
    return out


def train_one(x,y,batches,seed):
    torch.manual_seed(seed);net=Net()
    initial=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
    start=len(torch.nn.utils.parameters_to_vector(net.parameters()))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    for ix,n in batches:
        a=np.rot90(x[ix],n%4,axes=(-2,-1));a=a[...,::-1] if n>=4 else a
        image=torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(1)
        opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(net(image),torch.from_numpy(y[ix]).float())
        loss.backward();opt.step()
    return predict(net,x),initial,start


def metrics(y,p):
    yes=p>=.5;pos=y==1;tp=int((yes&pos).sum());fp=int((yes&~pos).sum());tn=int((~yes&~pos).sum());fn=int((~yes&pos).sum())
    both=len(np.unique(y))==2
    return dict(ship=int(pos.sum()),explicit_nonship=int((~pos).sum()),tp=tp,fp=fp,tn=tn,fn=fn,
        average_precision=float(average_precision_score(y,p)) if both else None,
        auroc=float(roc_auc_score(y,p)) if both else None,balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)) if both else None,
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None)


def main():
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    x,y,days,base,dist,excluded=load_windows();train=np.isin(days,DAYS[:3]);held=~train
    subsets={'training_three':train, **{d:days==d for d in DAYS[3:]},'held_two':held,
             'held_two_at_least_1km':held&(dist>=1000)}
    provenance={};predictions={};runs={}
    for seed in SEEDS:
        batches=schedule(y,np.flatnonzero(train),seed)
        descriptor=hashlib.sha256(b''.join(np.r_[ix,n].astype('<i8').tobytes() for ix,n in batches)).hexdigest()
        initials=[];runs[str(seed)]={}
        for mode in MODES:
            p,init,n=train_one(x[mode],y,batches,seed);initials.append(init)
            predictions[f'{mode}_{seed}']=p
            runs[str(seed)][mode]={name:metrics(y[sel],p[sel]) for name,sel in subsets.items()}
        assert len(set(initials))==1
        provenance[str(seed)]=dict(initial_parameters=initials[0],batch_and_augmentation_indices=descriptor)
    avg={k:np.mean([predictions[f'{k}_{s}'] for s in SEEDS],axis=0) for k in MODES}
    avg['constant']=np.full(len(y),.5);avg['original_proposal']=base
    ensemble={k:{name:metrics(y[sel],p[sel]) for name,sel in subsets.items()} for k,p in avg.items()}
    write(HERE/'results.json',dict(days=list(DAYS),train_dates=list(DAYS[:3]),held_dates=list(DAYS[3:]),
        zero_or_incomplete_common_windows=excluded,seeds=SEEDS,updates=96,batch_size=32,parameters=n,threshold=.5,
        shared_initialization_and_sampling=provenance,by_seed=runs,ensemble=ensemble,
        prior_rd_total_boxes_evaluated=False,october_accessed=False,formal_test_scored=False))
    np.savez_compressed(CACHE/'scores.npz',**predictions)


if __name__=='__main__':main()
