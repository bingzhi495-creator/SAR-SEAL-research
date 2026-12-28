"""Train shared segmenters. No Test path is opened by this executable."""
import argparse, time, json, os, itertools
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

SEEDS=(17,29,43)
PAIRS=[(i,i) for i in range(4)]+list(itertools.combinations(range(4),2))
STEPS=900
BS=8
SIDE=224

def block(i,j):
    return nn.Sequential(nn.Conv2d(i,j,3,padding=1,bias=False),nn.BatchNorm2d(j),nn.SiLU(),
                         nn.Conv2d(j,j,3,padding=1,bias=False),nn.BatchNorm2d(j),nn.SiLU())

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=block(4,16);self.b=block(16,32);self.c=block(32,48);self.d=block(48,64)
        self.upc=block(112,48);self.upb=block(80,32);self.upa=block(48,16)
        self.out=nn.Conv2d(16,1,1)
    def forward(self,x):
        # in [0,1], two exposures without a privileged channel
        z=x.sqrt()
        hp=z-F.avg_pool2d(z,9,stride=1,padding=4,count_include_pad=False)
        inp=torch.stack((z.sum(1)*2-1,(z[:,0]-z[:,1]).abs()*4,
                         hp.sum(1)*4,(hp[:,0]-hp[:,1]).abs()*6),1)
        a=self.a(inp.contiguous(memory_format=torch.channels_last))
        b=self.b(F.max_pool2d(a,2));c=self.c(F.max_pool2d(b,2));d=self.d(F.max_pool2d(c,2))
        def up(t,u):return torch.cat((F.interpolate(t,scale_factor=2,mode='nearest'),u),1)
        return self.out(self.upa(up(self.upb(up(self.upc(up(d,c)),b)),a)))[:,0].float()

def meta(data):
    sig=data['sig']
    keys,idx,inv=np.unique(sig,return_index=True,return_inverse=True)
    groups=[np.flatnonzero(inv==i) for i in range(len(keys))]
    y=data['y']
    pos=y.any((1,2))
    assert all(len(set(pos[g]))==1 for g in groups)
    # unique groups first; balanced fold counts within positive/clean
    rng=np.random.default_rng(20261228)
    f=np.full(len(groups),-1)
    for k in [True,False]:
        ix=rng.permutation(np.flatnonzero(pos[idx]==k))
        f[ix]=np.arange(len(ix))%4
    fold=f[inv]
    w=1/np.bincount(inv)[inv]
    return groups,fold,w

def batches(data,ids,w,seed,steps):
    x=data['x'];y=data['y']
    positive=[np.argwhere(a) for a in y]
    prior=w[ids]/w[ids].sum()
    rng=np.random.default_rng(seed)
    for _ in range(steps):
        indices=rng.choice(ids,BS,p=prior)
        batch=np.empty((BS,3,SIDE,SIDE),dtype=np.uint8)
        for j,k in enumerate(indices):
            if len(positive[k]) and rng.random()<0.55:
                center=positive[k][rng.integers(len(positive[k]))]
                r,c=np.clip(center-rng.integers(SIDE//6,5*SIDE//6,2),0,512-SIDE)
            else:r,c=rng.integers(0,513-SIDE,2)
            crop=np.s_[r:r+SIDE,c:c+SIDE]
            a,b=PAIRS[rng.integers(len(PAIRS))]
            batch[j,0]=x[k,a][crop];batch[j,1]=x[k,b][crop]
            batch[j,2]=y[k][crop]
            v=np.rot90(batch[j],int(rng.integers(4)),axes=(1,2))
            if rng.random()<0.5:v=v[:,:,::-1]
            batch[j]=v.copy()
        yield torch.from_numpy(batch)

@torch.no_grad()
def predict(model,x,device):
    model.eval()
    out=[]
    for a,b in PAIRS:
        pred=[]
        for st in range(0,len(x),6):
            z=torch.from_numpy(np.ascontiguousarray(x[st:st+6][:,[a,b]])).to(device).float()/255
            p=model(z).sigmoid()
            assert torch.isfinite(p).all()
            pred.append((p*255).round().byte().cpu().numpy())
        out.append(np.concatenate(pred))
    return np.stack(out,axis=1)

def fit(data,ids,w,seed,device,steps):
    torch.manual_seed(seed)
    model=Net().to(device,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.005)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00015)
    amp=device=='cuda'
    scaler=torch.cuda.amp.GradScaler(enabled=amp)
    weight=torch.tensor(6.,device=device)
    hist=[]
    losses=[]
    for i,b in enumerate(batches(data,ids,w,seed,steps),1):
        b=b.to(device,non_blocking=True).float()
        target=b[:,2]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device,enabled=amp):
            logits=model(b[:,:2]/255)
        p=logits.sigmoid()
        yy=target.sum((1,2))
        dice=(2*(p*target).sum((1,2))+1)/(p.sum((1,2))+yy+1)
        loss=F.binary_cross_entropy_with_logits(logits,target,pos_weight=weight)+((1-dice)*(yy>0)).mean()
        scaler.scale(loss).backward()
        scaler.step(opt);scaler.update();sched.step()
        losses.append(loss.detach())
        if i%100==0 or i==steps:
            v=torch.stack(losses).mean().item()
            assert np.isfinite(v)
            hist.append(round(v,6));losses=[]
    return model,hist

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    ap.add_argument('--steps',type=int,default=STEPS)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=ap.parse_args()
    torch.set_num_threads(3)
    if args.device=='cuda':torch.backends.cudnn.allow_tf32=True
    inp=dict(np.load(args.folder/'Train.npz'))
    groups,fold,w=meta(inp)
    print('device',torch.cuda.get_device_name() if args.device=='cuda' else 'cpu','unique',len(groups),flush=True)
    for seed in args.seeds:
        dest=args.folder/str(seed)
        dest.mkdir(exist_ok=True)
        if (dest/'history.json').exists():
            h=json.loads((dest/'history.json').read_text())
            assert h['steps']==args.steps and h['seed']==seed
            print('already complete',dest,flush=True);continue
        hist=dict(seed=seed,steps=args.steps,bs=BS,crop=SIDE,fold_sizes=np.bincount(fold).tolist(),
                  torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
                  gpu=torch.cuda.get_device_name() if args.device=='cuda' else 'cpu',runs=[])
        oof=np.zeros((len(fold),len(PAIRS),512,512),np.uint8)
        seen=np.zeros(len(fold))
        for f in [0,1,2,3,-1]:
            tick=time.perf_counter()
            fitidx=np.flatnonzero(fold!=f)
            model,losses=fit(inp,fitidx,w,seed,args.device,args.steps)
            hist['parameters']=sum(p.numel() for p in model.parameters())
            if f>=0:
                val=np.flatnonzero(fold==f)
                assert not set(inp['sig'][val]) & set(inp['sig'][fitidx])
                oof[val]=predict(model,inp['x'][val],args.device)
                seen[val]+=1
            else:
                torch.save(model.state_dict(),dest/'final.pt')
            entry=dict(fold=f,loss=losses,seconds=round(time.perf_counter()-tick,2))
            hist['runs'].append(entry)
            print(args.folder.name,seed,entry,flush=True)
        assert (seen==1).all()
        np.save(dest/'oof.npy',oof)
        (dest/'history.json').write_text(json.dumps(hist,indent=2))
if __name__=='__main__': main()
