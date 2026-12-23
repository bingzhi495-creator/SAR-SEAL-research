"""Fine-tune a ship prompt decoder by supervising each raster on its native lattice."""
from pathlib import Path
import sys, math, time, argparse, copy
import torch
from torch.nn import functional as F
import numpy as np
HERE=Path(__file__).resolve().parent
NIGHT=HERE.parent/'sar_night_20261223'
sys.path.insert(0,str(NIGHT))
import ship_head as ship
from ship_head import phase, digest, read, save, fields, Archive, roster, NAMES

def bank(work):
    folder=work/'native'
    doc=read(folder/'index.json')
    assert doc['train']==NAMES['train'] and doc['kept']==8901
    x=torch.empty((8901,3,128,128),dtype=torch.uint8,device='cuda')
    pos=0
    blocks=[]
    for name,h in doc['bins'].items():
        assert digest(folder/name)==h
        with np.load(folder/name,allow_pickle=False) as d:
            img=d['native']
            x[pos:pos+len(img)].copy_(torch.from_numpy(img))
            blocks.append(d['geometry'])
            pos+=len(img)
    assert pos==len(x)
    coords=torch.tensor(np.concatenate(blocks),device='cuda',dtype=torch.float32)
    # Only windows entirely supported by the native training cache.
    return x,coords,torch.where(coords[:,4]<114)[0]

def grid(px,py):
    return torch.stack([px[:,None,:].expand(-1,len(py[0]),-1),
                        py[:,:,None].expand(-1,-1,len(px[0]))],-1)

def step_native(net,cache,a,step):
    x,coords,ids=cache
    idx=ids[torch.randint(len(ids),(a.batch,),device='cuda')]
    rows=x[idx].float()
    geom=coords[idx]
    wh=geom[:,:2]
    center=geom[:,2:4]+.5*geom[:,4:5]
    wh=wh*torch.exp((.06*torch.randn_like(wh)).clamp(-.22,.22))
    center=center+(torch.randn_like(wh)*(.024*wh+.25)).clamp(-2.5,2.5)
    side=(torch.maximum(wh.amax(1,keepdim=True)*1.75+8,wh.new_tensor(80.)) *
          (.86+.14*torch.rand((a.batch,1),device='cuda'))).clamp_max(118)
    start=center-.5*side
    p=(torch.arange(a.size,device='cuda')+.5)/a.size
    pos=(start[:,:,None]+side[:,:,None]*p)/64-1
    sample=grid(pos[:,0],pos[:,1])
    gray=F.grid_sample(rows[:,:1],sample,align_corners=False)/255
    gray=(gray*(.86+.28*torch.rand((a.batch,1,1,1),device='cuda'))).clamp(0,1)
    prompt=phase.features(gray,torch.zeros_like(wh),wh,side[:,0],a.size)
    rot=(step-1)%4
    inp=prompt.rot90(rot,(2,3))
    if rot%2:inp=inp[:,[0,1,3,2,4]]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        y,q=net(inp.contiguous(memory_format=torch.channels_last))
    y=y.rot90(-rot,(2,3)).float()
    truth=rows[:,1:]
    # Raw image/vertex sample i is at i+.5. The area mask has its sample at i+1.
    # Make the same two separate inverse projections as decide.paint.
    if a.variant=='resize':
        target=torch.cat([F.grid_sample(truth[:,:1],sample-.5/64,align_corners=False),
                          F.grid_sample(truth[:,1:],sample,align_corners=False)],1)
        return phase.loss(y,q,target,torch.ones_like(side[:,0]))
    axis=torch.arange(128,device='cuda')
    shift=y.new_tensor([1.,.5]) if a.variant=='native' else y.new_tensor([.5,.5])
    offset=(axis[None,:]+shift[:,None])[None,:,None,:]
    uv=2*(offset-start[:,None,:,None])/side[:,None,:,None]-1
    uv=uv.flatten(0,1)
    back=grid(uv[:,0],uv[:,1])
    probs=F.grid_sample(y.sigmoid().flatten(0,1)[:,None],back,align_corners=False)
    pred=torch.logit(probs.reshape_as(truth),eps=1e-5)
    return phase.loss(pred,q,truth,torch.ones_like(side[:,0]))

def fit(a):
    a.out.mkdir()
    start=time.perf_counter()
    net=ship.load(a,a.initial).train().to('cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    cache=phase.table(argparse.Namespace(work=a.work))
    native=bank(a.work)
    torch.manual_seed(a.seed)
    optim=torch.optim.AdamW([{'params':net.enc.parameters()},
        {'params':[v for k,v in net.named_parameters()if not k.startswith('enc.')]}],
        lr=.00025,weight_decay=.012,fused=True)
    old=list(ema.parameters());params=list(net.parameters())
    running=[];trace=[]
    for step in range(1,a.steps+1):
        scale=min(1,step/80)*(.55+.45*math.cos(math.pi*step/a.steps))
        for group,base in zip(optim.param_groups,[.000028,.00024]):group['lr']=scale*base
        optim.zero_grad(set_to_none=True)
        if step%5==0:
            # Preserve large vessels, negative proposals and background scores.
            im,t,occ=phase.batch(cache,a,step)
            with torch.autocast('cuda',dtype=torch.bfloat16): y,q=net(im)
            loss,iou=phase.loss(y,q,t,occ)
        else:loss,iou=step_native(net,native,a,step)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True)
        optim.step()
        with torch.no_grad():
            torch._foreach_lerp_(old,params,max(.015,2/(step+2)))
            for src,dst in zip(net.buffers(),ema.buffers()):dst.copy_(src)
        running.append(torch.stack([loss.detach(),iou.detach()]))
        if step in (1,5,a.steps) or step%100==0:
            l,v=torch.stack(running).mean(0).tolist()
            running.clear()
            row=dict(step=step,loss=l,iou=v,grad=float(norm),elapsed=round(time.perf_counter()-start,3))
            print(row,flush=True);trace.append(row)
    ck=a.out/'ema.pt'
    with ck.open('xb') as f:torch.save(ema.cpu().state_dict(),f)
    assert all(torch.equal(t,ema.state_dict()[k]) for k,t in torch.load(ck,weights_only=True,map_location='cpu').items())
    save(a.out/'done.json',dict(initial=a.initial,initial_weight=digest(a.night/a.initial/'ema.pt'),
        training=digest(a.work/'native/index.json'),samples=len(native[2]),source=digest(Path(__file__)),
        head=digest(Path(ship.__file__)),phase=digest(Path(phase.__file__)),trace=trace,
        parameters=sum(p.numel() for p in net.parameters()),variant=a.variant,batch=a.batch,
        steps=a.steps,seed=a.seed,weights=digest(ck)))

def load(a,path):
    meta=read(path/'done.json')
    assert meta['source']==digest(Path(__file__)) and meta['weights']==digest(path/'ema.pt')
    assert meta['head']==digest(Path(ship.__file__)) and meta['phase']==digest(Path(phase.__file__))
    model=ship.load(a,meta['initial'])
    model.load_state_dict(torch.load(path/'ema.pt',map_location='cpu',weights_only=True))
    return model.eval()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('work','night','out'):p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--initial',default='m_iso_8113')
    p.add_argument('--variant',choices=['native','resize','unshifted'],required=True)
    p.add_argument('--seed',default=8501,type=int)
    p.add_argument('--steps',default=1600,type=int)
    p.add_argument('--batch',default=16,type=int)
    a=p.parse_args()
    a.size=160
    assert a.steps>0 and a.batch>=4
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.44)
    fit(a)
