"""Learn local vertex corrections and a pixel-area residual on the exact native grid.
Only predictions of the independently fitted dual-grid model feed this head.
"""
from pathlib import Path
import argparse,sys,copy,time,math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parent))
import detail_data as data
from detail_data import read,save,digest,Archive,NAMES,roster,native
from phase import newnet,unit
from fields import apply
from decide import paint

class LocalBlock(nn.Module):
    def __init__(self,n,k=1):
        super().__init__()
        self.path=nn.Sequential(nn.Conv2d(n,n,3,padding=k,dilation=k,groups=4,bias=False),nn.BatchNorm2d(n),
                 nn.SiLU(),nn.Conv2d(n,n,1,bias=False),nn.BatchNorm2d(n),nn.ChannelShuffle(2))
    def forward(self,x):
        return F.silu(self.path(x)+x)
class ResidualGrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.pixel=nn.Sequential(unit(12,32),LocalBlock(32))
        self.ctx=nn.Sequential(unit(32,48,3,2),LocalBlock(48),LocalBlock(48,2),unit(48,32))
        self.out=nn.Sequential(unit(64,32),LocalBlock(32),nn.Conv2d(32,2,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
    def forward(self,g,p):
        # p: aligned area, centered area, centered integer fill. Native output has no second shift.
        a,m,v=p.split(1,1)
        grad=F.max_pool2d(v,3,1,1)+F.max_pool2d(-v,3,1,1)
        gx=F.avg_pool2d(F.pad(g,(0,1,0,1)),2,1)
        hi=g-F.avg_pool2d(g,5,1,2)
        l=torch.log1p(8*g)
        t=torch.cat((g,gx,hi,l,a,m,v,v-m,a-m,grad,g*v,4*a*(1-a)),1)
        fine=self.pixel(t.contiguous(memory_format=torch.channels_last))
        z=self.ctx(fine)
        out=self.out(torch.cat((fine,F.interpolate(z,scale_factor=2,mode='bilinear',align_corners=False)),1))
        base=torch.cat((a,v),1).clamp(.003,.997).logit()
        return base+out.float()

def sample_fields(prob,geo):
    # Same native projection for training and inference including patch origin.
    return np.stack([paint(geo,prob[i].astype('f'),off,off,(0,0),(128,128)) for i,off in ((0,-.5),(0,0),(1,0))])

def prepare(a):
    src=a.work/'native'
    out=a.work/'polish'
    out.mkdir()
    info=read(src/'index.json')
    assert info['train']==NAMES['train'] and info['source']==digest(Path(data.__file__))
    model=newnet(a.work,'dual1').to(device='cuda',memory_format=torch.channels_last)
    chunks={}
    start=time.perf_counter()
    for i,(name,h) in enumerate(info['bins'].items()):
        fn=src/name
        assert digest(fn)==h
        with np.load(fn,allow_pickle=False) as z:
            rows=[(x,y[:2],y[2:]) for x,y in zip(z['images'],z['geometry'])]
        fields=[]
        for off in range(0,len(rows),32):
            p,q,g=apply(model,rows[off:off+32],160,2)
            fields.extend([sample_fields(x,y) for x,y in zip(p,g)])
        f=out/(Path(name).stem+'.npy')
        np.save(f,np.rint(np.asarray(fields)*255).astype('u1'))
        chunks[name]=digest(f)
        if i%5==0:print(i,time.perf_counter()-start,flush=True)
    save(out/'index.json',dict(chunks=chunks,weight=digest(a.work/'dual1'/'ema.pt'),cache=digest(src/'index.json'),
         seconds=time.perf_counter()-start,source=digest(Path(__file__))))

def train(a):
    out=a.work/'polish'
    src=a.work/'native'
    receipt=read(out/'index.json')
    assert digest(src/'index.json')==receipt['cache'] and digest(Path(__file__))==receipt['source']
    meta=read(src/'index.json')
    seed=7315
    torch.manual_seed(seed)
    n=meta['kept']
    buf=torch.empty((n,6,128,128),dtype=torch.uint8,device='cuda')
    i=0
    for name,h in receipt['chunks'].items():
        f=out/(Path(name).stem+'.npy')
        assert digest(f)==h and digest(src/name)==meta['bins'][name]
        with np.load(src/name,allow_pickle=False) as z:
            z1=z['native']
        buf[i:i+len(z1),:3].copy_(torch.from_numpy(z1))
        buf[i:i+len(z1),3:].copy_(torch.from_numpy(np.load(f,allow_pickle=False)))
        i+=len(z1)
    assert i==n==8901
    model=ResidualGrid().to(device='cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,fused=True,weight_decay=.01)
    params=[x for x in model.state_dict().values()if x.is_floating_point()]
    shadow=[x for x in ema.state_dict().values()if x.is_floating_point()]
    start=time.perf_counter()
    trace=[];scores=[]
    for step in range(1,a.steps+1):
        batch=buf[torch.randint(n,(a.batch,),device='cuda')].float()
        image=batch[:,:1]/255
        target=batch[:,1:3]
        p=batch[:,3:]/255
        # Avoid flipping the asymmetric COCO cell convention.
        v=torch.rand((a.batch,1,1,1),device='cuda')
        image=(image*(.94+.12*v)).clamp_max(1)
        power=.84+.32*torch.rand_like(v)
        p=(p.clamp(.001,.999).logit()*power).sigmoid()
        opt.param_groups[0]['lr']=.0015*min(step/90.,1.)*(.54+.46*math.cos(step/a.steps*math.pi))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):z=model(image,p)
        prob=z.sigmoid()
        dims=(-1,-2)
        bce=F.binary_cross_entropy_with_logits(z,target,reduction='none')
        border=F.max_pool2d(target,3,1,1)+F.max_pool2d(-target,3,1,1)
        dice=1-(2*(target*prob).sum(dims)+1)/((target+prob).sum(dims)+1)
        value=(dice+5*bce.mean(dims)+.28*(bce*border).sum(dims)/border.sum(dims).clamp_min(1)).mean()
        value.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(shadow,params,max(.009,3/(step+2)))
        scores.append(float(value.detach()))
        if step in (1,10,a.steps) or step%100==0:
            r=dict(step=step,loss=float(np.mean(scores)),grad=float(grad),seconds=time.perf_counter()-start,
                   peak_mib=torch.cuda.max_memory_reserved()//(2**20))
            trace.append(r);scores.clear()
            print(r,flush=True)
    f=out/'ema.pt'
    with f.open('xb') as fp:torch.save(ema.cpu().state_dict(),fp)
    save(out/'train.json',dict(steps=a.steps,batch=a.batch,source=digest(Path(__file__)),features=digest(out/'index.json'),
           parameters=sum(p.numel() for p in model.parameters()),seed=seed,trace=trace,sha256=digest(f),examples=n))
    check=load(a.work)
    assert all(torch.equal(x,check.state_dict()[k])for k,x in ema.state_dict().items())

def load(work):
    f=work/'polish'/'ema.pt'
    info=read(f.parent/'train.json')
    assert digest(f)==info['sha256'] and info['source']==digest(Path(__file__))
    model=ResidualGrid()
    model.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'))
    return model.eval()

@torch.inference_mode()
def predict(model,rows):
    g,p=map(np.stack,zip(*rows))
    x=torch.from_numpy(g[:,None]).cuda().float()/255
    y=torch.from_numpy(p).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x,y)
    out=z.sigmoid().half().cpu().numpy()
    assert np.isfinite(out).all()
    return out

@torch.inference_mode()
def evaluate(a):
    src=a.folder/a.input
    srcinfo=read(src/'fields.json')
    assert all(digest(src/name)==h for name,h in srcinfo['cache'].items())
    assert digest(a.folder/'boxes.json')==srcinfo['proposals']
    db=read(a.folder/'boxes.json')
    meta=db['meta']
    assert not meta['oracle']
    files=roster(a.root,a.work,meta['split'],a.manifest)
    raw=Archive(a.root)
    model=load(a.work).to(device='cuda',memory_format=torch.channels_last)
    p=np.load(src/'p.npy',mmap_mode='r')
    geometry=np.load(src/'geometry.npy')
    out=a.folder/(a.input+'_native')
    out.mkdir()
    n=len(p)
    pred=np.lib.format.open_memmap(out/'x.npy',mode='w+',shape=(n,2,128,128),dtype='float16')
    origins=[]
    batch=[]
    index=0
    start=time.perf_counter()
    for iid,name in files.items():
        im=raw.image(name)
        for b in db['data'][str(iid)]:
            x=np.rint((np.array(b[:2])+b[2:4])*.5-64).astype(int)
            origins.append(x)
            g=geometry[index].copy()
            g[:2]-=x
            batch.append((native(im,x),sample_fields(p[index],g)))
            index+=1
            if len(batch)==a.batch or index==n:
                pred[index-len(batch):index]=predict(model,batch)
                if index//2000!=(index-len(batch))//2000:print(index,flush=True)
                batch.clear()
    assert index==n
    raw.close()
    elapsed=time.perf_counter()-start
    pred.flush()
    del pred
    np.save(out/'origin.npy',np.asarray(origins))
    save(out/'native.json',dict(source=digest(Path(__file__)),elapsed=elapsed,images=len(files),boxes=n,
          sha256=digest(out/'x.npy'),origin=digest(out/'origin.npy'),fields=digest(src/'fields.json'),
          weight=digest(a.work/'polish/ema.pt')))
    print(index,elapsed)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['prepare','train','eval'])
    for k in ('work','root','folder','manifest'):p.add_argument('--'+k,type=Path)
    p.add_argument('--input',default='main')
    p.add_argument('--steps',type=int,default=2200)
    p.add_argument('--batch',type=int,default=24)
    a=p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    {'prepare':prepare,'train':train,'eval':evaluate}[a.task](a)
