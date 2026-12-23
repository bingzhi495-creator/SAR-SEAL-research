"""Mask supervision for incomplete hulls. Reuse the dual-grid fit loop and final EMA."""
from pathlib import Path
import sys,argparse
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_domain_train_20261223'))
import train_mask as tm
from train_mask import read,save,digest,phase

def auxiliary(logits,target,occ):
    p=logits.float().sigmoid()
    t=target.float()
    dims=(-2,-1)
    inter=(p*t).sum(dims)
    miss=((1-p)*t).sum(dims)
    spill=(p*(1-t)).sum(dims)
    # Tversky with a greater weight for missed foreground than for spill.
    asym=1-(inter+1)/(inter+.72*miss+.28*spill+1)
    # Preserve fore/aft support of an oblique hull in both image axes.
    # Pool before comparison to keep a one-pixel displacement inexpensive.
    axes=0.
    for dim in dims:
        u=p.amax(dim);v=t.amax(dim)
        axes=axes+((v-u).relu()+.42*(u-v).relu()).sum(-1)/(v.sum(-1)+2)
    loss=(.64*asym+.075*axes).mean(1)
    return (loss*occ).sum()/occ.sum().clamp_min(1.)

def fit(a):
    before=phase.loss;table=tm.table
    info={}
    def sample(folder,seed,device):
        (x,y,pos,neg),meta=table(folder,seed,device)
        if a.hull:
            # Keep the normal positives, and add long boxes to about 1/3 of draws.
            long=pos[y[pos,:2].amax(1)>=110]
            assert len(long)
            count=max(1,round(len(pos)*.5/len(long)))
            info.update(long=len(long),duplicates=count)
            pos=torch.cat([pos,long.repeat(count)])
        return (x,y,pos,neg),meta
    def loss(logits,q,t,occ):
        standard,iou=before(logits,q,t,occ)
        return (standard+auxiliary(logits,t,occ) if not a.standard else standard),iou
    tm.table=sample;phase.loss=loss
    tm.fit(a)
    rec=read(a.out/'train.json')
    save(a.out/'completion.json',dict(source=digest(Path(__file__)),history=digest(a.out/'train.json'),
         weights=rec['weights'],train=rec['samples']['sha256'],long_pool=info,extra_loss=not a.standard))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('dataset','night','out'):p.add_argument('--'+k,type=Path,required=True)
    for k,v in dict(seed=9513,steps=1800,batch=16).items():p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--hull',action='store_true')
    p.add_argument('--standard',action='store_true')
    p.set_defaults(check=False,encoder_lr=2e-5,head_lr=1.2e-4)
    fit(p.parse_args())
