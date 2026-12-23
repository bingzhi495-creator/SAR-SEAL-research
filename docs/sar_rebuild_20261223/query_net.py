"""Residual candidate scoring on top of frozen self-trained SAR detections. No RF inputs."""
import argparse,sys,math,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from query_data import digest,read,save,PINS,K
SEEDS=(9101,9102,9103)
ARMS=('00','10','01','11')
def layer(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,2,1,bias=False),nn.GroupNorm(4,b),nn.SiLU())

class CandidateQuery(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.ring=arm[0]=='1'
        self.peer=arm[1]=='1'
        self.encoder=nn.Sequential(layer(3,16),layer(16,24),layer(24,32),layer(32,40),nn.Flatten())
        self.query=nn.Sequential(nn.Linear(163,64),nn.LayerNorm(64),nn.SiLU())
        self.memory=nn.Sequential(nn.Linear(9,32),nn.SiLU(),nn.Linear(32,48))
        self.key=nn.Linear(64,16)
        self.score=nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        axis=(torch.arange(32)+.5)/32-.5
        r=torch.maximum(axis.abs()[None,:],axis.abs()[:,None])*2.8
        ring=((r>=.76)&(r<=1.30)).float()
        self.register_buffer('guard',(ring/ring.sum())[None,None])
    def forward(self,d,i):
        x=d['image'][i,None].float()/255
        if self.training:
            x=(x*(torch.rand(len(i),1,1,1,device=x.device)*.30+.85)).clamp(0,1)
            if self.turn&1:x=x.flip(2)
            if self.turn&2:x=x.flip(3)
        log=torch.log1p(8*x)
        # Identical support and tensor sizes, change only background estimator.
        w=self.guard if self.ring else torch.ones_like(self.guard)/1024
        mu=(log*w).sum((2,3),keepdim=True)
        dev=(((log-mu).square()*w).sum((2,3),keepdim=True)+.04).sqrt()
        z=torch.cat([x,log,(log-mu)/dev],1)
        g=d['geom'][i]
        q=self.query(torch.cat((self.encoder(z.contiguous(memory_format=torch.channels_last)),g),1))
        j=d['neighbors'][i]
        rel=d['relation'][i]
        valid=d['valid'][i]
        if not self.peer:
            j=i[:,None].expand_as(j)
            rel=torch.zeros_like(rel)
            valid=torch.zeros_like(valid)
        self_token=torch.cat((g,torch.zeros_like(rel[:,0])),1)[:,None]
        tokens=torch.cat((self_token,torch.cat((d['geom'][j],rel),2)),1)
        key,val=self.memory(tokens).split((16,32),2)
        gate=(self.key(q)[:,None]*key).sum(2)*.25
        gate=gate.masked_fill(~F.pad(valid,(1,0),value=True),-1e4).softmax(1)
        context=(gate[:,:,None]*val).sum(1)
        return self.score(torch.cat((q,context),1)).flatten()

def data(folder,split):
    f=folder/(split+'.npz')
    m=read(f.with_suffix('.meta.json'))
    assert m['source']==digest(HERE/'query_data.py') and m['sha256']==digest(f)
    assert m['split']==split and m['proposal']==PINS[split]
    with np.load(f,allow_pickle=False) as d:
        return {k:torch.from_numpy(d[k]).to('cuda') for k in d.files}

@torch.inference_mode()
def infer(net,d):
    net.eval()
    v=torch.cat([net(d,i).sigmoid() for i in torch.arange(len(d['geom']),device='cuda').split(512)])
    assert v.isfinite().all()
    return v.cpu().numpy()

def train(a):
    d=data(a.folder,'train')
    val=data(a.folder,'val')
    a.out.mkdir()
    n=len(d['target'])
    assert n==28103
    records={}
    for seed in SEEDS:
        for arm in ARMS:
            start=time.perf_counter()
            tag=arm+'_'+str(seed)
            torch.manual_seed(seed)
            net=CandidateQuery(arm).to('cuda',memory_format=torch.channels_last)
            optim=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.01,fused=True)
            losses=[];trace=[]
            for step in range(1200):
                optim.param_groups[0]['lr']=.0016*min(1,(step+1)/50)*(.525+.475*math.cos(math.pi*step/1200))
                i=torch.randint(n,(128,),device='cuda')
                net.turn=step%4
                y=d['target'][i]
                logits=net(d,i)
                loss=F.binary_cross_entropy_with_logits(logits,y)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3,error_if_nonfinite=True)
                optim.step()
                losses.append(loss.detach())
                if step%300==299:
                    trace.append(float(torch.stack(losses).mean()))
                    losses.clear()
            v=infer(net,val)
            weight=a.out/(tag+'.pt')
            with weight.open('xb') as f:torch.save(net.state_dict(),f)
            ref=CandidateQuery(arm).to('cuda',memory_format=torch.channels_last)
            ref.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
            assert np.allclose(v,infer(ref,val),atol=1e-6)
            f=a.out/(tag+'.npy')
            np.save(f,v)
            records[tag]=dict(arm=arm,seed=seed,loss=trace,parameters=sum(p.numel() for p in net.parameters()),
                weights=digest(weight),val=digest(f),seconds=round(time.perf_counter()-start,2))
            print(tag,trace,records[tag]['seconds'],flush=True)
    save(a.out/'training.json',dict(steps=1200,batch=128,source=digest(Path(__file__)),
        input_source=digest(HERE/'query_data.py'),train=read(a.folder/'train.meta.json'),
        val=read(a.folder/'val.meta.json'),runs=records,torch=torch.__version__))
    print('VERIFIED',len(records))
def test(a):
    plan=read(a.plan)
    assert digest(a.plan)==a.pin and digest(a.model/'training.json')==plan['training']
    hist=read(a.model/'training.json')
    assert hist['source']==digest(Path(__file__)) and hist['input_source']==digest(HERE/'query_data.py')
    x=data(a.folder,'test')
    a.out.mkdir()
    pins={}
    for arm in sorted(set([plan['arm'],'11'])):
        ys=[]
        for seed in SEEDS:
            tag=arm+'_'+str(seed)
            f=a.model/(tag+'.pt')
            assert hist['runs'][tag]['weights']==digest(f)
            net=CandidateQuery(arm).to('cuda',memory_format=torch.channels_last)
            net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
            ys.append(infer(net,x))
        f=a.out/(arm+'.npy')
        np.save(f,np.mean(ys,axis=0))
        pins[arm]=digest(f)
    save(a.out/'receipt.json',dict(plan=a.pin,scores=pins,input=read(a.folder/'test.meta.json')))
    print('VERIFIED',pins)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['train','test'])
    for k in ('folder','out','model','plan'):p.add_argument('--'+k,type=Path,required=k in ('folder','out'))
    p.add_argument('--pin')
    a=p.parse_args()
    assert __debug__
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.backends.cudnn.allow_tf32=True
    (train if a.task=='train' else test)(a)
