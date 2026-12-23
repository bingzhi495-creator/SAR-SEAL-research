"""Warm-started self-contained proposal discovery. Factor S = source window, R = box-sized support."""
from pathlib import Path
import argparse,sys,time,copy,math
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_night_20261223'))
import det_experiment as base
from det_experiment import detector as det,read,digest,save
from crops import Archive,roster,NAMES
SEED=9211
INITIAL='3aefa8df75ff6a2d7cd2ff027679a5801301a819d36e4314d4fbc5de0ce13f7b'
ARMS=['00','01','10','11']

class SourceWindows:
    def __init__(self,s):
        self.large=s
        self.rng=np.random.default_rng(SEED)
    def __getattr__(self,key):
        return getattr(self.rng,key)
    def choice(self,original):
        a=self.rng.choice(original)
        b=self.rng.choice([544,608,672,736,800,800])
        gate=self.rng.random()<.5
        return b if self.large and gate else a

class ReferenceDetector(nn.Module):
    def __init__(self,net,adaptive):
        super().__init__()
        self.net=net
        self.adaptive=adaptive
        self.cls=net.centers
        self.reg=net.bounds
        self.net.centers=nn.Identity()
        self.net.bounds=nn.Identity()
        self.value=det.conv(80,12,1)
        self.mix=nn.Sequential(det.conv(80+12*3+6,64,1),det.conv(64,48),nn.Conv2d(48,6,1))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
        rays=torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
        self.register_buffer('rays',torch.cat([.32*rays,.78*rays]))
    def forward(self,x):
        y,_,seg=self.net(x)
        cls,reg=self.cls(y),self.reg(y)
        v=self.value(y)
        b,c,h,w=v.shape
        r=reg.detach().float().permute(0,2,3,1)
        yy,xx=torch.meshgrid(torch.arange(h,device=x.device),torch.arange(w,device=x.device),indexing='ij')
        loc=torch.stack((xx,yy),-1).float()+.5
        if self.adaptive:
            center=loc+r[...,:2].clamp(-2,2)
            wh=(det.MEAN/det.S*r[...,2:].clamp(-3,3.5).exp()).clamp(1.5,42)
        else:
            center=loc+torch.zeros_like(r[...,:2])
            wh=torch.ones_like(center)*5
        points=center.unsqueeze(3)+wh.unsqueeze(3)*self.rays
        grid=points*points.new_tensor([2/w,2/h])-1.
        z=F.grid_sample(v.float(),grid.reshape(b,h,w*8,2),align_corners=False,padding_mode='border')
        z=z.reshape(b,c,h,w,8)
        inside=z[...,:4].mean(-1)
        outside=z[...,4:].mean(-1)
        axis=z[...,0:2].mean(-1)-z[...,2:4].mean(-1)
        delta=self.mix(torch.cat((y,cls,reg,inside,inside-outside,axis),1).contiguous(memory_format=torch.channels_last))
        return cls+delta[:,:2],reg+delta[:,2:],seg

def original(a):
    assert digest(a.night/'d_base_8201/ema.pt')==INITIAL
    return base.load(a.night/'d_base_8201')
def train(a):
    folder=a.out/a.arm
    folder.mkdir()
    torch.manual_seed(SEED)
    det.SIDE=384;det.N=96
    sampler=det.Sampler(a.work/'cnn/train')
    assert sampler.meta['source']==base.TRAIN and len(sampler.objects)==9127
    sampler.rng=SourceWindows(a.arm[0]=='1')
    model=ReferenceDetector(original(a),a.arm[1]=='1').to('cuda',memory_format=torch.channels_last)
    model.train()
    model.net.enc.eval().requires_grad_(False)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    fresh=[];warm=[]
    for k,p in model.named_parameters():
        if p.requires_grad:(fresh if k.startswith(('value.','mix.')) else warm).append(p)
    opt=torch.optim.AdamW([{'params':warm},{'params':fresh}],lr=.00025,weight_decay=.01,fused=True)
    def values(net):
        return [v for k,v in net.state_dict().items() if not k.startswith('net.enc.') and v.is_floating_point()]
    src=values(model);dst=values(ema)
    start=time.perf_counter();trace=[];losses=[]
    for step in range(1,1801):
        x,fg,ix,target=sampler.batch(8)
        x=(x.float()*(.82+.36*torch.rand(8,1,1,1,device='cuda'))/255).clamp(0,1)
        for group,lr in zip(opt.param_groups,[.00010,.00075]):
            group['lr']=lr*min(step/100,1)*(.55+.45*math.cos(math.pi*step/1800))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(x)
        v=det.objective(pred,fg,ix,target)
        v.backward()
        norm=nn.utils.clip_grad_norm_(warm+fresh,4.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(dst,src,max(.012,2/(step+2)))
        losses.append(v.detach())
        if step in (1,10,50) or step%200==0:
            row=dict(step=step,loss=float(torch.stack(losses).mean()),norm=float(norm),seconds=round(time.perf_counter()-start,2))
            print(a.arm,row,flush=True);trace.append(row);losses.clear()
    weight=folder/'ema.pt'
    with weight.open('xb') as f:torch.save(ema.cpu().state_dict(),f)
    assert all(torch.equal(ema.state_dict()[k],v) for k,v in torch.load(weight,map_location='cpu',weights_only=True).items())
    save(folder/'training.json',dict(arm=a.arm,trace=trace,seed=SEED,batch=8,steps=1800,weights=digest(weight),
        source=digest(Path(__file__)),parameters=sum(p.numel() for p in model.parameters()),
        trained=sum(p.numel() for p in warm+fresh),fresh=sum(p.numel() for p in fresh),initial=INITIAL,
        sampler=digest(Path(det.__file__)),train=NAMES['train']))
    print('TRAINED',a.arm,flush=True)

@torch.inference_mode()
def predict(a):
    model=original(a)
    pin=INITIAL
    if a.arm!='old':
        folder=a.out/a.arm
        m=read(folder/'training.json')
        assert m['source']==digest(Path(__file__)) and m['sampler']==digest(Path(det.__file__))
        pin=digest(folder/'ema.pt')
        assert pin==m['weights'] and m['arm']==a.arm and m['initial']==INITIAL
        model=ReferenceDetector(model,a.arm[1]=='1')
        model.load_state_dict(torch.load(folder/'ema.pt',map_location='cpu',weights_only=True))
    if a.split=='test':
        assert digest(a.plan)==a.pin
        sel=read(a.plan)
        assert sel['arm']==a.arm and sel['weights']==pin and sel['source']==digest(Path(__file__))
    folder=a.out/(a.arm+'_'+a.split)
    folder.mkdir()
    model=model.to('cuda',memory_format=torch.channels_last).eval()
    files=roster(a.root,a.work,a.split,a.manifest)
    d=Archive(a.root)
    rows={};start=time.perf_counter()
    try:
        for i,(k,file) in enumerate(files.items()):
            views=base.inference.detect_views(model,d.image(file),(512,800),4)
            rows[str(k)]=base.inference.fuse(list(views.values()))
            if i%250==0:print(a.arm,a.split,i,round(time.perf_counter()-start,2),flush=True)
    finally:d.close()
    save(folder/'multi.json',rows)
    save(folder/'infer.json',dict(images=len(files),views=8,roster=NAMES[a.split],split=a.split,weights=pin,
        source=digest(Path(__file__)),sha256=digest(folder/'multi.json'),arm=a.arm,seconds=time.perf_counter()-start))
    print('PREDICTED',a.arm,a.split,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','work','night','out','manifest','plan'):p.add_argument('--'+k,type=Path,required=k not in ('manifest','plan'))
    p.add_argument('--pin')
    p.add_argument('--split',choices=['val','test'],default='val')
    p.add_argument('--arms',nargs='+',choices=ARMS+['old'],default=['old']+ARMS)
    a=p.parse_args()
    assert __debug__
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.42)
    a.out.mkdir(exist_ok=True)
    for a.arm in a.arms:
        if a.split=='val' and a.arm!='old':train(a)
        predict(a)
    print('VERIFIED',a.arms)
