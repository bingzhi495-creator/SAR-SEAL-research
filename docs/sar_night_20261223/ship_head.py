"""Joint optimization of the dual raster decoder with local line support. VAL only."""
import argparse,sys,math,time,copy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'sar_design_20261222'
sys.path.insert(0,str(PREV))
import phase,fields
from crops import read,save,digest,roster,Archive,NAMES

class Support(phase.DualGrid):
    def __init__(self,variant,init=None):
        super().__init__(init)
        assert variant in ('iso','axis')
        self.variant=variant
        # Two radii. Every line averages five samples on the stride-2 grid.
        directions=[]
        for i in (1,2):
            kernel=torch.zeros(4,1,4*i+1,4*i+1)
            for j,(x,y) in enumerate(((1,0),(0,1),(1,1),(1,-1))):
                for d in (-2,-1,0,1,2):kernel[j,0,2*i+y*d*i,2*i+x*d*i]=.2
            directions.append(kernel.repeat(3,1,1,1))
        self.register_buffer('near',directions[0])
        self.register_buffer('far',directions[1])
        self.project=nn.Sequential(phase.unit(30,40,1),phase.unit(40,32),nn.ChannelShuffle(2),phase.unit(32,32))
        self.mask=nn.Sequential(phase.unit(38,24),nn.Conv2d(24,2,1))
        nn.init.zeros_(self.mask[-1].weight)
        nn.init.zeros_(self.mask[-1].bias)
    def forward(self,x):
        y,q=super().forward(x)
        g=x[:,:1]
        l=torch.log1p(8*g)*.5
        p=y.sigmoid()
        z=F.avg_pool2d(torch.cat((l,p),1),2)
        def lines(kernel):
            out=F.conv2d(z,kernel,padding=kernel.size(-1)//2,groups=3)
            a=out.reshape(len(x),3,4,*z.shape[-2:]).float()
            # The control removes angular information, preserving tensor shapes and all trained layers.
            if self.variant=='iso':a=a.mean(2,keepdim=True).expand_as(a)
            return (a-z[:, :,None]).flatten(1,2)
        structural=torch.cat([z,lines(self.near),lines(self.far),F.avg_pool2d(x[:,1:4],2)],1)
        f=self.project(structural.contiguous(memory_format=torch.channels_last))
        high=l-F.avg_pool2d(l,5,1,2,count_include_pad=False)
        residual=self.mask(torch.cat((F.interpolate(f,scale_factor=2,mode='bilinear',align_corners=False),
                                      g,high,p,4*p*(1-p)),1))
        return y+residual.float(),q

def train(a):
    folder=a.night/a.tag
    folder.mkdir()
    torch.manual_seed(a.seed)
    cache=phase.table(argparse.Namespace(work=a.night))
    net=Support(a.variant,a.init).to('cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    # The same sampling random stream is used in the two trained controls.
    torch.manual_seed(a.seed+123)
    groups=[{'params':net.enc.parameters()},{'params':[p for n,p in net.named_parameters()if not n.startswith('enc.')]}]
    opt=torch.optim.AdamW(groups,lr=.001,weight_decay=.012,fused=True)
    targets=list(ema.parameters());params=list(net.parameters())
    src=list(net.buffers());dst=list(ema.buffers())
    start=time.perf_counter()
    stats=torch.zeros(2,device='cuda')
    trace=[]
    for step in range(1,a.steps+1):
        scale=step/180 if step<=180 else .035+.965*math.cos(.5*math.pi*(step-180)/(a.steps-180))**2
        for g,base in zip(opt.param_groups,[.00016,.00135]):g['lr']=scale*base
        x,t,occ=phase.batch(cache,a,step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):y,q=net(x)
        value,quality=phase.loss(y,q,t,occ)
        value.backward()
        norm=nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(targets,params,max(.008,3/(step+2)))
            for u,v in zip(dst,src):u.copy_(v)
            stats+=torch.stack([value.detach(),quality])
        if step in (1,10,a.steps) or step%100==0:
            prev=trace[-1]['step'] if trace else 0
            v,q=(stats/(step-prev)).tolist()
            row=dict(step=step,loss=v,train_iou=q,grad=float(norm),elapsed=round(time.perf_counter()-start,2),
                     peak_mib=torch.cuda.max_memory_reserved()//2**20)
            trace.append(row);stats.zero_();print(row,flush=True)
    f=folder/'ema.pt'
    with f.open('xb')as fp:torch.save(ema.cpu().state_dict(),fp)
    state=torch.load(f,map_location='cpu',weights_only=True)
    assert all(torch.equal(v,state[k]) for k,v in ema.state_dict().items())
    save(folder/'done.json',dict(weights=digest(f),init=digest(a.init),source=digest(Path(__file__)),
        phase=digest(Path(phase.__file__)),samples=digest(a.night/'chips/index.json'),variant=a.variant,
        params=sum(p.numel()for p in net.parameters()),steps=a.steps,size=a.size,batch=a.batch,seed=a.seed,trace=trace))

def load(a,name):
    if name=='old':return phase.newnet(a.work,'dual1')
    info=read(a.night/name/'done.json')
    if 'variant' not in info:return phase.newnet(a.night,name)
    assert info['source']==digest(Path(__file__)) and info['phase']==digest(Path(phase.__file__))
    f=a.night/name/'ema.pt'
    assert digest(f)==info['weights']
    m=Support(info['variant'])
    m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
    return m.eval()

@torch.inference_mode()
def infer(a):
    source=a.folder/'boxes.json'
    record=read(source);meta=record['meta']
    assert meta['split']=='val' and not meta['oracle'] and meta['roster']==NAMES['val']
    files=roster(a.root,a.work,'val')
    assert list(map(str,files))==list(record['data']) and len(files)==meta['images']==552
    assert 0<meta['boxes']<=55200 and len(set(a.models))==len(a.models)
    nets=[load(a,name).to(device='cuda',memory_format=torch.channels_last) for name in a.models]
    weights={name:read((a.work/'dual1' if name=='old'else a.night/name)/'done.json')['weights']for name in a.models}
    out=a.folder/'main'
    out.mkdir()
    n=a.size
    count=meta['boxes']
    pred=np.lib.format.open_memmap(out/'p.npy',mode='w+',shape=(count,2,n,n),dtype='float16')
    qs=np.empty((count,11),np.float32);g=np.empty((count,3),np.float32)
    items=[];done=0
    db=Archive(a.root);start=time.perf_counter()
    for iid,name in files.items():
        gray=db.image(name)
        for ex in fields.examples(gray,record['data'][str(iid)],n,.93):
            items.append(ex)
            if len(items)==32 or done+len(items)==count:
                rows=[fields.apply(model,items,n,4)for model in nets]
                end=done+len(items)
                pred[done:end]=np.mean([r[0]for r in rows],0,dtype=np.float32)
                qs[done:end]=np.mean([r[1]for r in rows],0,dtype=np.float32)
                g[done:end]=rows[0][2]
                if end//1000!=done//1000:print(end,round(time.perf_counter()-start,2),flush=True)
                done=end;items.clear()
    db.close()
    assert done==count and not items and np.isfinite(qs).all()
    pred.flush()
    del pred
    np.save(out/'q.npy',qs);np.save(out/'geometry.npy',g)
    save(out/'fields.json',dict(source=digest(Path(__file__)),phase=digest(Path(phase.__file__)),
        weights=weights,proposals=digest(source),meta=meta,size=n,tta=4,batch=32,zoom=.93,
        elapsed=time.perf_counter()-start,cache={f:digest(out/f) for f in ('p.npy','q.npy','geometry.npy')}))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('fit','val'))
    for k in ('night','work','root','init','folder'):p.add_argument('--'+k,type=Path)
    p.add_argument('--tag')
    p.add_argument('--models',nargs='+')
    p.add_argument('--variant',choices=('axis','iso'))
    p.add_argument('--seed',type=int,default=8111)
    p.add_argument('--batch',type=int,default=20)
    p.add_argument('--steps',type=int,default=9600)
    p.add_argument('--size',type=int,default=160)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.56)
    cv2.setNumThreads(1)
    (train if a.mode=='fit'else infer)(a)
