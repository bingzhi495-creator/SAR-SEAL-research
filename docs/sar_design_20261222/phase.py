"""Train paired vertex and area readouts from ImageNet features and SAR intensities.
Training and inference share the same box geometry. No pretrained ship or mask model.
"""
import argparse,sys,time,math,copy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crops
from data import read,save,digest,NAMES
RESNET='0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'
def unit(n,m,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(n,m,k,stride,k//2,bias=False),nn.BatchNorm2d(m),nn.SiLU())
def resize(x,z):return F.interpolate(x,size=z.shape[-2:],mode='bilinear',align_corners=False)
class Axial(nn.Module):
    """Select long-axis context from the box-conditioned response, independently at each site."""
    def __init__(self,c):
        super().__init__()
        self.squeeze=unit(c,c//2,1)
        self.a=nn.Conv2d(c//2,c//2,(1,7),padding=(0,3),groups=2,bias=False)
        self.b=nn.Conv2d(c//2,c//2,(7,1),padding=(3,0),groups=2,bias=False)
        self.select=nn.Conv2d(c//2,c//2,1)
        self.out=nn.Sequential(nn.BatchNorm2d(c//2),nn.SiLU(),nn.Conv2d(c//2,c,1,bias=False),nn.ChannelShuffle(2))
    def forward(self,x):
        y=self.squeeze(x)
        z=torch.lerp(self.a(y),self.b(y),self.select(y).sigmoid())
        return x+self.out(z)
class Merge(nn.Module):
    def __init__(self,n,skip,m,axis=False):
        super().__init__()
        self.side=unit(skip,m,1)
        self.main=unit(n,m,1)
        self.up=nn.Sequential(unit(m*2,m),Axial(m) if axis else nn.Identity(),unit(m,m))
    def forward(self,x,skip):
        return self.up(torch.cat([resize(self.main(x),skip),self.side(skip)],1))
class DualGrid(nn.Module):
    def __init__(self,pretrained=None):
        super().__init__()
        enc=resnet50(weights=None)
        if pretrained:
            assert digest(pretrained)==RESNET
            enc.load_state_dict(torch.load(pretrained,weights_only=True,map_location='cpu'))
        del enc.fc,enc.avgpool
        self.enc=enc
        self.raw=nn.Sequential(unit(8,24),unit(24,24))
        self.context=nn.Sequential(unit(24,32,3,2),unit(32,64,1))
        self.seed=unit(2048,256,1)
        self.pre=unit(64,64,1)
        self.up=nn.ModuleList([Merge(256,1024,160),Merge(160,512,112,True),
                              Merge(112,256,80,True),Merge(80,64,48),Merge(48,24,32)])
        self.vertex=nn.Conv2d(32,1,1)
        self.cell=nn.Sequential(unit(36,24),nn.Conv2d(24,1,1))
        self.quality=nn.Sequential(nn.Linear(256+80+32,128),nn.SiLU(),nn.Linear(128,11))
    def forward(self,x):
        # [intensity, soft box membership, two edge distances, Gaussian center]
        g,p,dx,dy,center=x.split(1,1)
        l=torch.log1p(7*g)*.5
        high=l-F.avg_pool2d(l,5,1,2,count_include_pad=False)
        inp=torch.cat((g,l,high,p,dx,dy,center,p*g),1).contiguous(memory_format=torch.channels_last)
        raw=self.raw(inp)
        grey=torch.cat(((g-.485)/.229,(g-.456)/.224,(g-.406)/.225),1)
        e=self.enc
        stem=e.relu(e.bn1(e.conv1(grey.contiguous(memory_format=torch.channels_last))))
        stem=stem+self.context(raw)
        a=e.layer1(e.maxpool(stem))
        b=e.layer2(a)
        c=e.layer3(b)
        d=self.seed(e.layer4(c))
        y=self.up[0](d,c)
        y=self.up[1](y,b)
        mid=self.up[2](y,a)
        y=self.up[3](mid,self.pre(stem))
        y=self.up[4](y,raw)
        v=self.vertex(y)
        prob=v.sigmoid()
        smooth=F.avg_pool2d(prob,3,1,1)
        lo=-F.max_pool2d(-prob,3,1,1)
        hi=F.max_pool2d(prob,3,1,1)
        area=self.cell(torch.cat((y,prob,smooth,lo,hi),1))
        # Estimate quality from deep context and uncertainty-weighted fine evidence.
        weight=(.1+p+4*prob*(1-prob)).detach()
        fine=(y.float()*weight).mean((2,3))/weight.mean((2,3))
        q=self.quality(torch.cat((d.float().mean((2,3)),mid.float().mean((2,3)),fine),1))
        return torch.cat((area,v),1).float(),q.float()

def features(g,delta,wh,s,n):
    axis=(torch.arange(n,device=g.device,dtype=torch.float32)+.5)/n-.5
    delta=delta[:,:,None]
    r=(axis*s[:,None,None]-delta).abs()
    edge=(wh[:,:,None]*.5-r)/(.06*wh[:,:,None]+1.1)
    gate=edge.sigmoid()
    radius=r/(.53*wh[:,:,None]).clamp_min(2.)
    p=gate[:,0,None,None,:]*gate[:,1,None,:,None]
    cen=(-.5*(radius[:,0,None,None,:].square()+radius[:,1,None,:,None].square())).exp()
    dx=(edge[:,0,None,None,:]*.28).tanh().expand_as(g)
    dy=(edge[:,1,None,:,None]*.28).tanh().expand_as(g)
    return torch.cat((g,p,dx,dy,cen),1)

def table(a):
    path=a.work/'chips'
    meta=read(path/'index.json')
    assert meta['roster']==NAMES['train'] and meta['source']==digest(Path(crops.__file__))
    n=meta['positive']+meta['negative']
    assert (n,meta['positive'])==(12217,9127)
    x=torch.empty((n,3,192,192),device='cuda',dtype=torch.uint8)
    labels=[]
    offset=0
    for f,h in meta['chunks'].items():
        assert digest(path/f)==h
        with np.load(path/f,allow_pickle=False) as data:
            t=torch.from_numpy(data['pix'])
            x[offset:offset+len(t)].copy_(t)
            labels.extend(data['labels'])
            offset+=len(t)
    assert offset==n
    labels=torch.as_tensor(np.asarray(labels),device='cuda')
    return x,labels,torch.where(labels[:,3]>0)[0],torch.where(labels[:,3]==0)[0]

def batch(cache,a,step):
    x,l,pos,neg=cache
    n=a.size
    k=a.batch
    nb=max(1,k//10)
    def sample(ids,num):return ids[torch.randint(len(ids),(num,),device='cuda')]
    idx=torch.cat((sample(pos,k-nb),sample(neg,nb)))
    lab=l[idx]
    wh=lab[:,:2]
    s=lab[:,2]
    occ=lab[:,3]
    amp=torch.rand((k,1),device='cuda')*1.05+.25
    err=torch.randn_like(wh)*(.06*wh+.45)*amp
    prompt_wh=wh*torch.exp((torch.randn_like(wh)*.14*amp).clamp(-.45,.45))
    # Apply a random view in physical pixel coordinates before feature generation.
    delta=(torch.rand_like(wh)-.5)*s[:,None]*.16
    fraction=.81+.19*torch.rand_like(s)
    axis=2*(torch.arange(n,device='cuda')+.5)/n-1
    c=axis*fraction[:,None]
    xy=c[:,None,:]+2*delta[:,:,None]/s[:,None,None]
    grid=torch.stack([xy[:,0,None,:].expand(-1,n,-1),xy[:,1,:,None].expand(-1,-1,n)],-1)
    arr=F.grid_sample(x[idx].float(),grid,align_corners=False,padding_mode='zeros')/255.
    g=arr[:,:1]
    gain=.84+.32*torch.rand((k,1,1,1),device='cuda')
    image=features((g*gain).clamp_max(1),err-delta,prompt_wh,s*fraction,n)
    target=arr[:,1:]
    if step&1:image,target=image.flip(3),target.flip(3)
    if step&2:image,target=image.flip(2),target.flip(2)
    if step&4:
        image=image.transpose(2,3)[:,[0,1,3,2,4]]
        target=target.transpose(2,3)
    return image,target,occ

def loss(logit,q,t,occ):
    dims=(-1,-2)
    bce=F.binary_cross_entropy_with_logits(logit,t,reduction='none')
    p=logit.sigmoid()
    dice=1-(2*(p*t).sum(dims)+1)/(p.sum(dims)+t.sum(dims)+1)
    band=F.max_pool2d(t,5,1,2)+F.max_pool2d(-t,5,1,2)
    contour=(bce*band).sum(dims)/band.sum(dims).clamp_min(1)
    spatial=4*bce.mean(dims)+dice*occ[:,None]+.42*contour
    with torch.no_grad():
        hit=p[:,0]>.5
        truth=t[:,0]>.5
        iou=(hit&truth).sum(dims)/(hit|truth).sum(dims).clamp_min(1)
        cuts=torch.linspace(.5,.95,10,device=t.device)
        quality=((iou[:,None]-cuts)/.038).sigmoid()*occ[:,None]
    qloss=F.binary_cross_entropy_with_logits(q[:,1:],quality)
    presence=F.binary_cross_entropy_with_logits(q[:,0],occ)
    return (.58*spatial[:,0]+.42*spatial[:,1]).mean()+.12*qloss+.12*presence,iou.sum()/occ.sum()

def newnet(work,name):
    rec=read(work/name/'done.json')
    f=work/name/'ema.pt'
    assert digest(f)==rec['weights'] and rec['source']==digest(Path(__file__))
    net=DualGrid()
    net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
    return net.eval()
def train(a):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.254)
    torch.manual_seed(a.seed)
    out=a.work/a.tag
    out.mkdir()
    start=time.perf_counter()
    cache=table(a)
    model=DualGrid(a.init).to(device='cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    trunk=list(model.enc.parameters());other=[p for k,p in model.named_parameters() if not k.startswith('enc.')]
    opt=torch.optim.AdamW([{'params':trunk},{'params':other}],lr=.001,weight_decay=.012,fused=True)
    trace=[]
    stats=torch.zeros(2,device='cuda')
    for step in range(1,a.steps+1):
        scale=step/180 if step<=180 else .035+.965*math.cos(.5*math.pi*(step-180)/(a.steps-180))**2
        for g,base in zip(opt.param_groups,[.00016,.00135]):g['lr']=scale*base
        x,t,occ=batch(cache,a,step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            y,q=model(x)
        value,iou=loss(y,q,t,occ)
        value.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),max(.008,3/(step+2)))
            for z,u in zip(ema.buffers(),model.buffers()):z.copy_(u)
            stats+=torch.stack((value.detach(),iou))
        if step in (1,10,a.steps) or step%100==0:
            prior=trace[-1]['step'] if trace else 0
            val,hit=(stats/(step-prior)).tolist()
            row=dict(step=step,loss=val,train_iou=hit,grad=float(norm),elapsed=round(time.perf_counter()-start,2),
                peak_mib=torch.cuda.max_memory_reserved()//(2**20))
            trace.append(row)
            print(row,flush=True)
            stats.zero_()
        if step in (1200,2700) and step<a.steps:
            torch.save(ema.state_dict(),out/('ema_%d.pt'%step))
    ck=out/'ema.pt'
    torch.save(ema.cpu().state_dict(),ck)
    weights=digest(ck)
    check=torch.load(ck,weights_only=True,map_location='cpu')
    assert all(torch.equal(v,check[k]) for k,v in ema.state_dict().items())
    save(out/'done.json',dict(weights=weights,source=digest(Path(__file__)),init=digest(a.init),
         samples=digest(a.work/'chips'/'index.json'),steps=a.steps,size=a.size,batch=a.batch,
         params=sum(p.numel()for p in model.parameters()),seed=a.seed,trace=trace))
    print('finished',weights)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('work','init'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tag',default='phase1')
    p.add_argument('--batch',type=int,default=20)
    p.add_argument('--steps',type=int,default=4200)
    p.add_argument('--size',type=int,default=160)
    p.add_argument('--seed',type=int,default=6143)
    train(p.parse_args())
