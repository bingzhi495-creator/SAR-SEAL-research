"""Train a native-resolution occupancy correction on matched FIT patches, no detector updates."""
from pathlib import Path
import sys
import json
from hashlib import sha256
import argparse
import math
import time
import torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'rfdetr_ops_20261222')]
from source_heads import modules

KINDS=['shape','image','lie','shuffle','combo','shift']
INIT=5231


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p,info):
    with p.open('x',encoding='utf8') as fp:
        json.dump(info,fp,indent=2,allow_nan=False)
        fp.write('\n')


def chunks(folder):
    info=read(folder/'cache.json')
    assert info['width']==80 and info['minimum_score']==.02
    total=0
    for name,entry in info['files'].items():
        f=folder/name
        assert digest(f)==entry['sha256']
        d=torch.load(f,weights_only=True,map_location='cpu')
        x,ids=d['inputs'],d['index']
        assert len(x)==len(ids)==entry['count'] and x.shape[-2:]==(80,80)
        total+=len(ids)
        yield x,ids
    assert total==info['windows']


def band(z,r=2):
    p=(z>0).float()
    pool=lambda a:F.max_pool2d(a,1+2*r,1,r)
    return (pool(p)+pool(-p)>0)


def conv(a,b,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,k//2,bias=False),
                         nn.GroupNorm(4,b),nn.SiLU())


class Boundary(nn.Module):
    def __init__(self,kind,ops):
        super().__init__()
        self.kind=kind
        self.start=nn.Sequential(conv(8,16),conv(16,16))
        self.low=nn.Sequential(conv(16,24,3,2),conv(24,24),conv(24,24))
        self.out=nn.Sequential(conv(40,16),conv(16,16),nn.Conv2d(16,1,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        if kind in ('lie','combo','shift'):
            self.lie=ops['gauss'](3,3)
            self.lie.local_sum.requires_grad_(False)
            self.norm=nn.BatchNorm2d(2)
        if kind in ('shuffle','combo'):
            self.shuffle=ops['ShuffleUnitV1'](24,24)

    def forward(self,x):
        z,coarse,gray=x[:,:3].split(1,1)
        p=z.sigmoid()
        avg=lambda a,n:F.avg_pool2d(a,n,1,n//2,count_include_pad=False)
        shape=[(z/4).tanh(),(coarse/4).tanh(),((z-coarse-.25)/2).tanh(),p-avg(p,5)]
        if self.kind=='shape':
            extra=[p,avg(p,3),avg(p,7),coarse.sigmoid()]
        else:
            if self.kind=='shift':gray=gray.roll((17,23),dims=(2,3))
            a=torch.log1p(8*gray)
            mu=avg(a,11)
            c=((a-mu)/((avg(a*a,11)-mu.square()).clamp_min(0)+.04).sqrt()).tanh()
            extra=[2*gray-1,c]
            if hasattr(self,'lie'):
                pair=self.lie((.5+.5*c).expand(-1,3,-1,-1).contiguous())
                extra+=list(self.norm(torch.cat(pair,1)).split(1,1))
            else:
                extra+=[a-avg(a,3),avg(c,3)]
        high=self.start(torch.cat(shape+extra,1))
        low=self.low(high)
        if hasattr(self,'shuffle'):low=low+self.shuffle(low)
        delta=self.out(torch.cat([high,F.interpolate(low,scale_factor=2,mode='bilinear',
                                                       align_corners=False)],1))
        return z+4*(delta/4).tanh()*band(z)


def loss(x,y):
    z=x[:,0:1]
    gt=x[:,3:4]
    support=band(z)
    ce=F.binary_cross_entropy_with_logits(y,gt,reduction='none')
    avg=lambda a:a.sum((1,2,3))
    bce=avg(ce*support)/avg(support).clamp_min(1)
    p=(1.5*y).sigmoid()
    dice=1-(2*avg(p*gt)+1)/(avg(p+gt)+1)
    return (bce+1.5*dice).mean()


def setup():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(INIT)


def train(a):
    setup()
    ops=modules(a.source)
    cache=a.dest/str(a.seed)/'id/fit'
    info=read(cache/'cache.json')
    assert info['seed']==a.seed and info['split']=='fit' and info['images']==2937
    x=torch.cat([t for t,_ in chunks(cache)]).cuda()
    assert x.shape==(info['windows'],4,80,80)
    print('FIT',x.shape,flush=True)
    for kind in a.kinds:
        folder=a.dest/str(a.seed)/'heads'/kind
        folder.mkdir(parents=True)
        torch.manual_seed(INIT)
        net=Boundary(kind,ops).cuda().train()
        params=[p for p in net.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=.001,fused=True)
        gen=torch.Generator(device='cuda').manual_seed(INIT+1)
        history=[]
        record=dict(kind=kind,seed=a.seed,steps=a.steps,images=2937,patches=len(x),init=INIT,
                    batch=a.batch,lr=a.lr,params=sum(p.numel() for p in params),trace=history,
                    input_sha256=digest(cache/'cache.json'))
        start=time.perf_counter()
        for i in range(1,a.steps+1):
            b=x[torch.randint(len(x),(a.batch,),generator=gen,device='cuda')]
            if i%2:b=b.flip(3)
            if (i//2)%2:b=b.flip(2)
            if (i//4)%2:b=b.transpose(-1,-2)
            f=min(1,i/50)*(.08+.92*(1+math.cos(math.pi*max(0,i-50)/(a.steps-50)))/2)
            opt.param_groups[0]['lr']=f*a.lr
            opt.zero_grad(set_to_none=True)
            pred=net(b)
            if i==1:assert torch.equal(pred,b[:,:1])
            obj=loss(b,pred)
            obj.backward()
            norm=nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            if i in (1,2):
                assert float(norm)>0
                record['grad'+str(i)]=float(norm)
                if i==2:
                    assert net.start[0][0].weight.grad.abs().max()>0
                    if hasattr(net,'lie'):assert net.lie.conv_x.weight.grad.abs().max()>0
                    if hasattr(net,'shuffle'):assert net.shuffle.bottleneck[0].weight.grad.abs().max()>0
            opt.step()
            if i==1 or i%200==0 or i==a.steps:
                stat=dict(step=i,objective=float(obj),seconds=time.perf_counter()-start)
                history.append(stat)
                print(kind,i,round(stat['objective'],5),round(stat['seconds'],1),flush=True)
        net.eval()
        with torch.no_grad():
            assert all(torch.isfinite(t).all() for t in net.state_dict().values())
            test=x[:8]
            y=net(test)
            assert torch.equal(y[~band(test[:,:1])],test[:,:1][~band(test[:,:1])])
            assert (y-test[:,:1]).abs().max()>0
            path=folder/'net.pt'
            torch.save(net.state_dict(),path)
            record['sha256']=digest(path)
            loaded=Boundary(kind,ops).cuda()
            loaded.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
            assert torch.equal(y,loaded.eval()(test))
        write(folder/'train.json',record)


def parser():
    p=argparse.ArgumentParser()
    for name in ('dest','source'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--kinds',nargs='+',choices=KINDS,default=KINDS)
    p.add_argument('--seed',type=int,choices=[5202,5203],required=True)
    return p


if __name__=='__main__':
    p=parser()
    p.add_argument('--steps',type=int,default=1200)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--lr',type=float,default=.002)
    train(p.parse_args())
