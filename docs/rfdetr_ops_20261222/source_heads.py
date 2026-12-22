"""Train candidate refinement and quality heads on FIT109 only, CPU."""
import argparse
import ast
from copy import deepcopy
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from probe_sources import sources, definitions

ARMS=['conv','lie','gauss','shuffle','cbam','former','snake','combo']


def modules(root):
    src=sources(root)
    ops={}
    for tag,f,extra in [('lie','LIE.py',[]),('gauss','guess.py',['gaussian_kernel'])]:
        ops[tag]=definitions(src,f,extra+['TargetSensitiveConv','LIEModule'])['LIEModule']
    ops.update(definitions(src,'KD/new_student_model.py',['channel_shuffle','ShuffleUnitV1']))
    teacher=definitions(src,'KD/teacher_model.py',['ChannelAttention','SpatialAttention','CBAM_block','batch_former'])
    ops.update({k:teacher[k] for k in ['CBAM_block','batch_former']})
    orig=definitions(src,'dsconv.py',['DSConv','DSC'])['DSConv']
    # Retain per-sample flattened offset. Change just the four gather indices in memory.
    tree=deepcopy(src['dsconv.py'])
    fixed=[]
    for n in ast.walk(tree):
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in (
                'index_a0','index_c0','index_a1','index_c1'):
            v=n.value.left
            assert isinstance(v.op,ast.Sub) and v.right.id=='base' and v.left.id in ('base_y0','base_y1')
            n.value.left=v.left
            fixed.append(n.targets[0].id)
    assert len(set(fixed))==len(fixed)==4
    ds=definitions({'dsconv.py':tree},'dsconv.py',['DSConv','DSC'])['DSConv']
    ops['snake']=ds
    with torch.no_grad():
        torch.manual_seed(20261222)
        for axis in [0,1]:
            layer=ds(8,8,9,1,axis,True).eval()
            ref=orig(8,8,9,1,axis,True).eval()
            ref.load_state_dict(layer.state_dict())
            x=torch.rand(3,8,16,16)
            out=layer(x)
            single=torch.cat([ref(i[None]) for i in x])
            x[0].zero_()
            diff=float((out-single).abs().max())
            pert=float((out[1:]-layer(x)[1:]).abs().max())
            assert diff<1e-4 and pert==0
            print('fixed',axis,diff,pert,flush=True)
        former=ops['batch_former'](64,4).eval()
        x=torch.rand(3,16,8,8)
        assert torch.allclose(per_object(former,x),torch.cat([former(i[None]) for i in x]),atol=1e-5)
    return ops


def per_object(block,x):
    # Original module on one ROI at a time, vectorized across independent batch slots.
    return block.encoder(x.reshape(1,-1,64)).reshape_as(x)


def conv(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class SourceHead(nn.Module):
    def __init__(self,ops,name):
        super().__init__()
        self.name=name
        self.stem=nn.Sequential(conv(6,16),conv(16,16))
        self.tail=nn.Sequential(conv(32,16),conv(16,16))
        self.delta=nn.Conv2d(16,1,1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.quality=nn.Sequential(nn.Linear(34,24),nn.SiLU(),nn.Linear(24,1))
        if name in ('lie','gauss','combo'):
            self.lie=ops['lie' if name=='lie' else 'gauss'](3,3)
            self.xy=nn.Sequential(nn.BatchNorm2d(2),conv(2,16))
        if name in ('shuffle','combo'):
            self.path=nn.Sequential(*[ops['ShuffleUnitV1'](16,16) for _ in range(2)])
        elif name in ('cbam','former','snake'):
            self.path=ops['CBAM_block'](16,16)
        else:
            self.path=nn.Sequential(conv(16,16),conv(16,16))
        if name in ('former','combo'):
            self.att=ops['batch_former'](64,4)
        if name in ('snake','combo'):
            self.dual=nn.ModuleList([ops['snake'](16,8,9,1,i,True) for i in (0,1)])
            self.mix=conv(32,16,1)

    def forward(self,x):
        s=self.stem(x)
        if hasattr(self,'lie'):
            s=s+self.xy(torch.cat(self.lie(x[:,:1].expand(-1,3,-1,-1)),dim=1))
        z=F.avg_pool2d(s,2)
        r=self.path(z)
        if hasattr(self,'att'):
            r=r+F.interpolate(per_object(self.att,F.avg_pool2d(r,2)),size=16,mode='bilinear',align_corners=False)
        if hasattr(self,'dual'):
            r=self.mix(torch.cat([r]+[ds(z) for ds in self.dual],dim=1))
        v=self.tail(torch.cat([s,F.interpolate(r,size=32,mode='bilinear',align_corners=False)],dim=1))
        inside=x[:,2:3]
        pooled=(v*inside).sum((2,3))/inside.sum((2,3)).clamp_min(1)
        quality=self.quality(torch.cat([pooled,v.mean((2,3)),x[:,4:,0,0]],1))
        return 4*self.delta(v)[:,0].tanh(),quality.flatten().sigmoid()


def run(a):
    torch.set_num_threads(a.threads)
    ops=modules(a.source)
    with np.load(a.work/'fit.npz') as d:
        x,y,q=[torch.from_numpy(d[k]) for k in ('x','y','iou')]
    assert len(x)==927 and (q>=.3).sum()==667
    for name in a.arms:
        t=time.perf_counter()
        torch.manual_seed(a.seed)
        net=SourceHead(ops,name)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,.003,epochs=a.epochs,
                      steps_per_epoch=math.ceil(len(x)/32),pct_start=.15)
        g=torch.Generator().manual_seed(a.seed)
        receipt=dict(name=name,seed=a.seed,epochs=a.epochs,fit=len(x),torch=str(torch.__version__),
                     params=sum(p.numel() for p in net.parameters() if p.requires_grad),loss=[])
        print(name,receipt['params'],flush=True)
        for epoch in range(a.epochs):
            losses=[]
            for idx in torch.randperm(len(x),generator=g).split(32):
                xy=torch.cat([x[idx],y[idx,None]],1)
                k=int(torch.randint(8,(),generator=g))
                xy=torch.rot90(xy,k%4,(2,3))
                if k>=4:
                    xy=xy.flip(3)
                xx,yy=xy[:,:6].contiguous(),xy[:,6]
                target=q[idx]
                keep=target>=.3
                delta,qual=net(xx)
                logits=(xx[keep,3]*3+delta[keep])*1.7
                prob=logits.sigmoid()
                gt=yy[keep]
                cross=F.binary_cross_entropy_with_logits(logits,gt)
                dice=1-((2*(prob*gt).sum((1,2))+1)/((prob+gt).sum((1,2))+1)).mean()
                loss=2*cross+dice+1.5*F.mse_loss(qual,target)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                if epoch==0 and len(losses)==1:
                    receipt.update(grad_norm_step2=float(norm),active_step2=[
                        n for n,p in net.named_parameters() if p.grad is not None and p.grad.abs().max()>0])
                opt.step()
                sched.step()
                losses.append(float(loss.detach()))
                if a.smoke and len(losses)==2:
                    break
            receipt['loss'].append(float(np.mean(losses)))
            if a.smoke:
                break
        net.eval()
        with torch.no_grad():
            v=x[:4]
            d,qhat=net(v)
            ds,qs=net(v[1:2])
            err=max(float((ds-d[1]).abs().max()),float((qs-qhat[1]).abs().max()))
            assert err<.001,err
        print(name,round(time.perf_counter()-t,2),receipt['loss'][-1],err,flush=True)
        receipt['eval_batch_diff']=err
        if not a.smoke:
            folder=a.work/str(a.seed)/name
            folder.mkdir(parents=True)
            torch.save(net.state_dict(),folder/'head.pt')
            with (folder/'train.json').open('x') as f:
                json.dump(receipt,f,indent=2,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','work']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seed',type=int,default=5217)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
