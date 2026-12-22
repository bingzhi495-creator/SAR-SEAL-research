"""A ship detector trained from scratch on the 3090-image HRSID JPG training split."""
from pathlib import Path
import sys
import math
import time
import copy
import json
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from det_cnn_data import NAMES, arguments, read, save, digest

SEED=5482
SIDE=320
S=4
N=SIDE//S
MEAN=28.
LIMIT=.165


def conv(a,b,k=3,s=1,groups=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,k//2,bias=False,groups=groups),
                         nn.BatchNorm2d(b),nn.SiLU(inplace=True))


class Mix(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.net=nn.Sequential(conv(c,c//2,1),conv(c//2,c//2),nn.Conv2d(c//2,c,1,bias=False),
                               nn.BatchNorm2d(c),nn.ChannelShuffle(2))

    def forward(self,x):
        return F.silu(x+self.net(x))


class Detector(nn.Module):
    """LIE-inspired thresholded Gaussian contrast, channel shuffle and stride-4 center prediction."""
    def __init__(self):
        super().__init__()
        taps=torch.tensor([1.,2.,1.])/4.
        self.register_buffer('gaussian',torch.outer(taps,taps)[None,None])
        self.stem=nn.Sequential(conv(6,24,3,2),conv(24,24))
        dims=[24,48,72,112,160]
        self.down=nn.ModuleList(nn.Sequential(conv(a,b,3,2),conv(b,b),*[Mix(b) for _ in range(k)])
               for a,b,k in zip(dims,dims[1:],(1,2,2,2)))
        self.lat=nn.ModuleList(conv(a,64,1) for a in dims[1:])
        self.smooth=nn.ModuleList(conv(64,64) for _ in range(3))
        self.shallow=conv(24,24,3,2)
        self.mix=conv(88,64)
        self.cls=nn.Sequential(conv(64,48),conv(48,48),nn.Conv2d(48,2,1))
        self.reg=nn.Sequential(conv(64,64),conv(64,48),nn.Conv2d(48,4,1))
        self.seg=nn.Sequential(conv(64,32),nn.Conv2d(32,4,1),nn.PixelShuffle(2))
        with torch.no_grad():
            self.cls[-1].bias[0]=-4.
            self.seg[1].bias.fill_(-3.)

    def forward(self,x):
        z=torch.log1p(8*x)
        sensitive=F.conv2d(torch.sigmoid(2*(z-1.)),self.gaussian,padding=1)
        h=F.avg_pool2d(z,(1,7),1,(0,3))
        v=F.avg_pool2d(z,(7,1),1,(3,0))
        y=self.stem(torch.cat((x,z,sensitive,z-h,z-v,(h-v).abs()),1).contiguous(memory_format=torch.channels_last))
        short=self.shallow(y)
        feats=[]
        for block,proj in zip(self.down,self.lat):
            y=block(y)
            feats.append(proj(y))
        y=feats.pop()
        for layer,skip in zip(self.smooth,reversed(feats)):
            y=layer(skip+F.interpolate(y,size=skip.shape[-2:],mode='nearest'))
        y=self.mix(torch.cat((short,y),1))
        return self.cls(y),self.reg(y),self.seg(y)


class Sampler:
    def __init__(self,folder):
        self.rng=np.random.default_rng(SEED)
        self.meta=read(folder/'train.json')
        assert self.meta['names']==NAMES['train'] and len(self.meta['ids'])==3090
        for file,expected in self.meta['files'].items():
            assert digest(folder/file)==expected
        self.x=np.load(folder/'images.npy',mmap_mode='r',allow_pickle=False)
        self.y=np.load(folder/'foreground.npy',mmap_mode='r',allow_pickle=False)
        self.box=[np.array(b,'f').reshape(-1,4) for b in self.meta['boxes']]
        self.objects=[(i,(x+u)/2,(y+v)/2) for i,rows in enumerate(self.box) for x,y,u,v in rows]
        yy,xx=np.mgrid[-2:3,-2:3]
        self.offsets=np.stack((xx.ravel(),yy.ravel()),1)

    def crop(self):
        r=self.rng
        side=int(r.choice((224,256,288,320,320,320,352,384,448,512)))
        if r.random()<.78:
            i,cx,cy=self.objects[r.integers(len(self.objects))]
            x0,y0=np.clip(np.array([cx,cy])-r.uniform(.14,.86,size=2)*side,0,800-side).astype(int)
        else:
            i=r.integers(len(self.x))
            x0,y0=r.integers(0,801-side,size=2)
        x0,y0=(x0//2)*2,(y0//2)*2
        x1,y1=x0+side,y0+side
        pic=self.x[i,y0:y1,x0:x1]
        fg=self.y[i,y0//2:y1//2,x0//2:x1//2]
        b=(self.box[i]-np.array([x0,y0,x0,y0],'f')).clip(0,side)*(SIDE/side)
        b=b[np.min(b[:,2:]-b[:,:2],axis=1)>=2]
        if side!=SIDE:
            pic=cv2.resize(pic,(SIDE,SIDE),interpolation=cv2.INTER_LINEAR)
            fg=cv2.resize(fg,(SIDE//2,SIDE//2),interpolation=cv2.INTER_LINEAR)
        flip=r.integers(8)
        if flip&1:
            pic,fg=pic[:,::-1],fg[:,::-1]
            b[:,[0,2]]=SIDE-b[:,[2,0]]
        if flip&2:
            pic,fg=pic[::-1],fg[::-1]
            b[:,[1,3]]=SIDE-b[:,[3,1]]
        if flip&4:
            pic,fg=pic.T,fg.T
            b=b[:,[1,0,3,2]]
        return pic,fg,b

    def batch(self,n):
        im=np.empty((n,1,SIDE,SIDE),'u1')
        fg=np.empty((n,1,SIDE//2,SIDE//2),'u1')
        pieces=[]
        for i in range(n):
            im[i,0],fg[i,0],b=self.crop()
            if len(b):
                pieces.append(np.column_stack((np.full(len(b),i),b)))
        if not pieces:
            return self.batch(n)
        rows=np.concatenate(pieces)
        cen=(rows[:,1:3]+rows[:,3:5])/(2*S)
        size=rows[:,3:5]-rows[:,1:3]
        cell=cen.astype('i')[:,None,:]+self.offsets
        dx=cen[:,None,:]-(cell+.5)
        radius=np.clip(size[:,None,:]/(S*5),.64,1.6)
        dist=((dx/radius)**2).sum(2)
        rr,cc=np.where((dist<=2.45)&(cell>=0).all(2)&(cell<N).all(2))
        col,line=cell[rr,cc].T
        ix=(rows[rr,0].astype('i')*N+line)*N+col
        weight=np.exp(-.5*dist[rr,cc])
        # Keep only the nearest normalized center on collisions.
        best=np.argsort(-weight)
        uniq,first=np.unique(ix[best],return_index=True)
        keep=best[first]
        regression=np.column_stack((dx[rr,cc],size[rr],weight))[keep].astype('f')
        return [torch.from_numpy(t).to('cuda') for t in (im,fg,uniq.astype('int64'),regression)]


def objective(pred,fg,ix,targets):
    cls,reg,seg=[z.float() for z in pred]
    weight=targets[:,4]
    den=weight.sum().clamp_min(1)
    heat=cls[:,0].flatten()
    t=torch.zeros_like(heat)
    t[ix]=weight
    p=heat.sigmoid()
    center=(F.softplus(-heat)*(1-p).square()*t + F.softplus(heat)*p.square()*(1-t).pow(4)).sum()/den
    box=reg.permute(0,2,3,1).reshape(-1,4)[ix]
    shift=(box[:,:2]-targets[:,:2])*S
    logsize=box[:,2:].clamp(-3.,3.5)
    sizes=MEAN*logsize.exp()
    truth=targets[:,2:4]
    lo=torch.maximum(shift-.5*sizes,-.5*truth)
    hi=torch.minimum(shift+.5*sizes,.5*truth)
    common=(hi-lo).clamp_min(0).prod(1)
    union=sizes.prod(1)+truth.prod(1)-common
    iou=common/union.clamp_min(.001)
    err=F.smooth_l1_loss(shift/S,torch.zeros_like(shift),beta=.25,reduction='none').sum(1)
    wherr=F.smooth_l1_loss(logsize,(truth/MEAN).log(),beta=.12,reduction='none').sum(1)
    location=((2*(1-iou)+.7*err+.8*wherr)*weight).sum()/den
    q=F.binary_cross_entropy_with_logits(cls[:,1].flatten()[ix],iou.detach(),reduction='none')
    quality=(q*weight).sum()/den
    t=fg.float()/255
    bce=F.binary_cross_entropy_with_logits(seg,t)
    prob=seg.sigmoid()
    dice=1-(2*(prob*t).sum()+1)/(prob.sum()+t.sum()+1)
    return center+location+.5*quality+.5*(dice+5*bce)


def load_detector(work,tag='final'):
    path=Path(work)/(tag+'.pt')
    info=read(Path(work)/(tag+'.json'))
    assert info['train_names']==NAMES['train'] and digest(path)==info['sha256']
    model=Detector()
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
    return model.eval()


def train(args):
    torch.cuda.set_per_process_memory_fraction(LIMIT)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    started=time.perf_counter()
    samples=Sampler(args.work/'train')
    model=Detector().to(device='cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(model).requires_grad_(False).eval()
    params=sum(p.numel() for p in model.parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01,fused=True)
    src=[p for p in model.state_dict().values() if p.is_floating_point()]
    dst=[p for p in ema.state_dict().values() if p.is_floating_point()]
    trace=[]
    values=[]
    print('ready',params,len(samples.objects),flush=True)
    for step in range(1,args.steps+1):
        im,fg,ix,box=samples.batch(args.batch)
        x=im.float()/255
        gain=torch.rand((len(im),1,1,1),device='cuda')*.4+.8
        x=(x*gain).clamp_max(1.)
        scale=step/250 if step<=250 else .04+.48*(1+math.cos(math.pi*(step-250)/(args.steps-250)))
        opt.param_groups[0]['lr']=scale*args.lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=model(x)
        loss=objective(out,fg,ix,box)
        loss.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(dst,src,max(.006,2/(step+1)))
        values.append(float(loss.detach()))
        if step in (1,10,50) or step%100==0 or step==args.steps:
            record=dict(step=step,loss=float(np.mean(values)),grad=float(grad),
                        peak_MiB=torch.cuda.max_memory_reserved()//2**20,
                        elapsed=round(time.perf_counter()-started,3))
            trace.append(record)
            print(record,flush=True)
            values=[]
        if step%2000==0 or step==args.steps:
            tag='final' if step==args.steps else 'step'+str(step)
            path=args.work/(tag+'.pt')
            with path.open('xb') as f:
                torch.save({k:v.cpu() for k,v in ema.state_dict().items()},f)
            meta=dict(train_names=NAMES['train'],train_cache=digest(args.work/'train/train.json'),
                      code=digest(Path(__file__)),data_code=digest(HERE/'det_cnn_data.py'),sha256=digest(path),
                      init='random',seed=SEED,parameters=params,images=3090,train_boxes=len(samples.objects),
                      empty_masks=samples.meta['empty'],steps=step,batch=args.batch,lr=args.lr,ema=.994,
                      optimizer='AdamW',schedule='250 step warmup, cosine to 4 percent',side=SIDE,
                      crops=step*args.batch,training_size=SIDE,precision='bf16 autocast, fp32 loss',
                      trace=trace,elapsed_seconds=time.perf_counter()-started)
            save(args.work/(tag+'.json'),meta)
            print('saved',tag,meta['sha256'],flush=True)
    reloaded=load_detector(args.work)
    assert all(torch.equal(z.cpu(),reloaded.state_dict()[k]) for k,z in ema.state_dict().items())
    print('verified',flush=True)


if __name__=='__main__':
    p=arguments()
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--steps',type=int,default=8000)
    p.add_argument('--lr',type=float,default=.002)
    train(p.parse_args())
