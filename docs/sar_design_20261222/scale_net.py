"""Spatial competition between four encoder scales with a separate intensity-detail stream."""
from pathlib import Path
import argparse,sys,time,copy,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
sys.path.insert(0,str(Path(__file__).resolve().parent))
import det_cnn as c
from det_cnn import conv, Mix, Sampler, objective, read, save, digest, NAMES
from det_cnn_data import Archive
from phase import RESNET
from crops import roster
from det_cnn_predict import detect_views,fuse

class ScaleNet(nn.Module):
    def __init__(self,init=None):
        super().__init__()
        enc=resnet50(weights=None)
        if init:
            assert digest(init)==RESNET
            enc.load_state_dict(torch.load(init,map_location='cpu',weights_only=True))
        del enc.fc,enc.avgpool
        self.enc=enc
        self.texture=nn.Sequential(conv(6,32,3,2),conv(32,32),conv(32,48,3,2),Mix(48))
        self.lat=nn.ModuleList(nn.Sequential(conv(d,96,1),conv(96,96)) for d in (256,512,1024,2048))
        self.offer=nn.ModuleList(nn.Conv2d(96,1,1)for _ in range(4))
        self.local=nn.Conv2d(48,4,1)
        self.merge=nn.Sequential(conv(144,112),Mix(112),conv(112,96))
        self.fill=nn.Sequential(conv(96,64),nn.Conv2d(64,4,1))
        self.align=nn.Sequential(conv(100,96),conv(96,80))
        self.centers=nn.Sequential(conv(80,64),nn.Conv2d(64,2,1))
        self.bounds=nn.Sequential(conv(80,64),nn.Conv2d(64,4,1))
        with torch.no_grad():
            self.centers[-1].bias[0]=-4
    def forward(self,x):
        e=self.enc
        l=torch.log1p(8*x)
        a=F.avg_pool2d(l,(1,9),1,(0,4),count_include_pad=False)
        b=F.avg_pool2d(l,(9,1),1,(4,0),count_include_pad=False)
        bright=F.avg_pool2d(torch.sigmoid(2*(l-1)),3,1,1)
        tex=self.texture(torch.cat([x,l,l-a,l-b,bright,(a-b).abs()],1).contiguous(memory_format=torch.channels_last))
        grey=torch.cat(((x-.485)/.229,(x-.456)/.224,(x-.406)/.225),1)
        y=e.maxpool(e.relu(e.bn1(e.conv1(grey.contiguous(memory_format=torch.channels_last)))))
        allfeat=[];gates=[]
        for block,lat,g in zip([e.layer1,e.layer2,e.layer3,e.layer4],self.lat,self.offer):
            y=block(y)
            z=lat(y)
            if z.shape[-1]!=tex.shape[-1]:
                z=F.interpolate(z,size=tex.shape[-2:],mode='bilinear',align_corners=False)
            allfeat.append(z)
            gates.append(g(z))
        coeff=(torch.cat(gates,1)+self.local(tex)).softmax(1)
        # Residual floor keeps all source scales trainable.
        mix=sum(t*(.8*coeff[:,j:j+1]+.05) for j,t in enumerate(allfeat))
        y=self.merge(torch.cat([tex,mix],1))
        fg=self.fill(y)
        y=self.align(torch.cat((y,fg.sigmoid()),1))
        return self.centers(y),self.bounds(y),F.pixel_shuffle(fg,2)

def load(work):
    folder=work/'scale'
    f=folder/'ema.pt'
    meta=read(folder/'train.json')
    assert digest(f)==meta['sha256'] and meta['source']==digest(Path(__file__))
    net=ScaleNet()
    net.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'))
    return net.eval()

def train(a):
    seed=6277
    torch.manual_seed(seed)
    folder=a.work/'scale'
    folder.mkdir()
    c.SIDE=384
    c.N=c.SIDE//c.S
    start=time.perf_counter()
    cache=Sampler(a.work/'cnn/train')
    cache.rng=np.random.default_rng(seed)
    net=ScaleNet(a.init).to(device='cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    groups=[{'params':net.enc.parameters()},{'params':[p for n,p in net.named_parameters()if not n.startswith('enc.')]}]
    opt=torch.optim.AdamW(groups,lr=.0015,weight_decay=.01,fused=True)
    src=[p for p in net.state_dict().values() if p.is_floating_point()]
    dst=[p for p in ema.state_dict().values() if p.is_floating_point()]
    stats=[];losses=[]
    for step in range(1,a.steps+1):
        x,fg,ix,box=cache.batch(a.batch)
        gain=torch.rand((len(x),1,1,1),device='cuda')*.36+.82
        x=(x.float()*gain/255.).clamp_max(1)
        scale=step/220 if step<=220 else .05+.475*(1+math.cos(math.pi*(step-220)/(a.steps-220)))
        for g,lr in zip(opt.param_groups,(.00019,.0015)):g['lr']=scale*lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):out=net(x)
        val=objective(out,fg,ix,box)
        val.backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(dst,src,max(.006,2/(step+1)))
        losses.append(float(val.detach()))
        if step in (1,10,50,a.steps) or step%100==0:
            row=dict(step=step,loss=float(np.mean(losses)),grad=float(grad),elapsed=round(time.perf_counter()-start,2),
                     peak_mib=torch.cuda.max_memory_reserved()//(2**20))
            stats.append(row)
            print(row,flush=True)
            losses.clear()
        if step%2000==0 and step<a.steps:torch.save(ema.state_dict(),folder/('step%d.pt'%step))
    f=folder/'ema.pt'
    torch.save(ema.cpu().state_dict(),f)
    params=sum(p.numel() for p in net.parameters())
    save(folder/'train.json',dict(train_names=NAMES['train'],init=digest(a.init),sha256=digest(f),parameters=params,
        samples=digest(a.work/'cnn/train/train.json'),steps=a.steps,batch=a.batch,seed=seed,side=c.SIDE,
        trace=stats,source=digest(Path(__file__)),supervision=digest(Path(c.__file__))))
    check=load(a.work)
    assert all(torch.equal(t,check.state_dict()[k]) for k,t in ema.state_dict().items())
    print('verified',params,flush=True)

SIZES=(800,1024,1280,640)
def infer(a):
    db=Archive(a.root)
    files=roster(a.root,a.work,'val')
    net=load(a.work).to(device='cuda',memory_format=torch.channels_last)
    folder=a.work/'scale'
    out={k:{}for k in ('single','r4','multi')}
    start=time.perf_counter()
    for i,(iid,name) in enumerate(files.items(),1):
        image=db.image(name)
        z=detect_views(net,image,SIZES,4)
        for k,rows in [('single',[z[800,0]]),('r4',[z[800,r] for r in range(4)]),('multi',list(z.values()))]:
            out[k][str(iid)]=fuse(rows)
        if i%100==0:print(i,round(time.perf_counter()-start,2),flush=True)
    db.close()
    elapsed=time.perf_counter()-start
    results={}
    for k,rows in out.items():
        f=folder/(k+'.json')
        save(f,rows)
        results[k]=dict(sha256=digest(f),boxes=sum(map(len,rows.values())))
    save(folder/'infer.json',dict(images=len(files),elapsed=elapsed,results=results,weights=digest(folder/'ema.pt')))
    print('complete',elapsed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=('fit','val'))
    p.add_argument('--init',type=Path)
    for k in ('work','root'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=5600)
    p.add_argument('--batch',type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.202)
    (train if a.task=='fit'else infer)(a)
