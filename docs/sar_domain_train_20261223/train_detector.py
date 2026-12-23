"""Fine-tune the HRSID d_base_8201 ScaleNet on a single domain's train split.

--check runs one real minibatch on CPU, including AdamW, EMA and strict state
loading, and does not write files. A training run owns a fresh --out directory.
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import copy
import hashlib
import math
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'

import cv2
import numpy as np
import torch
from pycocotools import mask

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sar_night_20261223'))
import det_experiment as base
from det_experiment import detector, digest, read, save, require

INITIAL='3aefa8df75ff6a2d7cd2ff027679a5801301a819d36e4314d4fbc5de0ce13f7b'
SIDE=384


class TrainSampler(detector.Sampler):
    """Keep the original patch sampler, including augmentation and positive selection."""
    def __init__(self, root, seed):
        self.rng=np.random.default_rng(seed)
        db=read(root/'train.json')
        images=db['images']
        ids={row['id'] for row in images}
        require(len(images)==len(ids)==len({v['file_name'] for v in images})>0,'Training roster')
        require(len({t['id'] for t in db['annotations']})==len(db['annotations']),'Annotation IDs')
        ann=defaultdict(list)
        for t in db['annotations']:
            require(t['image_id'] in ids and t['category_id']==1 and not t.get('iscrowd')
                    and isinstance(t['segmentation'],list),'Expected ship polygons')
            ann[t['image_id']].append(t)
        self.x=np.zeros((len(images),800,800),dtype=np.uint8)
        self.y=np.zeros((len(images),400,400),dtype=np.uint8)
        self.box=[]
        self.empty=0
        chain=hashlib.sha256()
        for i,im in enumerate(images):
            name=im['file_name']
            require(Path(name).name==name and name.lower().endswith(('.jpg','.jpeg')),'Image name')
            raw=(root/'images'/name).read_bytes()
            chain.update(hashlib.sha256(raw).digest())
            gray=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
            h,w=im['height'],im['width']
            require(gray.shape==(h,w) and max(h,w)<=800,'Incompatible training image')
            top,left=(800-h)//2,(800-w)//2
            self.x[i,top:top+h,left:left+w]=gray
            areas=[];boxes=[]
            for t in ann[im['id']]:
                if not t['segmentation']:
                    self.empty+=1
                    continue
                rle=mask.merge(mask.frPyObjects(t['segmentation'],h,w))
                x,y,bw,bh=mask.toBbox(rle)
                if min(bw,bh)<=0:
                    self.empty+=1
                    continue
                boxes.append([left+x,top+y,left+x+bw,top+y+bh])
                areas.append(rle)
            if areas:
                canvas=np.zeros((800,800),np.uint8)
                canvas[top:top+h,left:left+w]=mask.decode(mask.merge(areas))*255
                self.y[i]=cv2.resize(canvas,(400,400),interpolation=cv2.INTER_AREA)
            self.box.append(np.asarray(boxes,'f').reshape(-1,4))
        self.objects=[(i,(x+u)/2,(y+v)/2) for i,b in enumerate(self.box) for x,y,u,v in b]
        require(len(self.objects)>0 and len(self.objects)+self.empty==len(db['annotations']),'Empty train')
        yy,xx=np.mgrid[-2:3,-2:3]
        self.offsets=np.stack((xx.ravel(),yy.ravel()),1)
        self.jpg=chain.hexdigest()

    def minibatch(self,n,device):
        # det_cnn.Sampler.batch hard-codes CUDA. Use its same stride-4 assignment
        # for both CPU checks and GPU fitting. Crops come from the inherited code.
        im=np.empty((n,1,SIDE,SIDE),'u1')
        fg=np.empty((n,1,SIDE//2,SIDE//2),'u1')
        for _ in range(100):
            pieces=[]
            for i in range(n):
                im[i,0],fg[i,0],b=self.crop()
                if len(b):
                    pieces.append(np.column_stack((np.full(len(b),i),b)))
            if pieces:break
        require(bool(pieces),'No valid target in 100 draws')
        rows=np.concatenate(pieces)
        stride=detector.S
        grid=SIDE//stride
        cen=(rows[:,1:3]+rows[:,3:5])/(2*stride)
        size=rows[:,3:5]-rows[:,1:3]
        cell=cen.astype('i')[:,None,:]+self.offsets
        dx=cen[:,None,:]-(cell+.5)
        radius=np.clip(size[:,None,:]/(stride*5),.64,1.6)
        dist=((dx/radius)**2).sum(2)
        rr,cc=np.where((dist<=2.45)&(cell>=0).all(2)&(cell<grid).all(2))
        col,line=cell[rr,cc].T
        ix=(rows[rr,0].astype('i')*grid+line)*grid+col
        weight=np.exp(-.5*dist[rr,cc])
        best=np.argsort(-weight)
        uniq,first=np.unique(ix[best],return_index=True)
        keep=best[first]
        regression=np.column_stack((dx[rr,cc],size[rr],weight))[keep].astype('f')
        require(len(uniq)>0,'Empty assignment')
        return [torch.from_numpy(t).to(device) for t in (im,fg,uniq.astype('int64'),regression)]


def fit(a):
    require(__debug__ and a.batch>0 and a.steps>0 and 0<a.backbone_lr<=a.head_lr,'Invalid settings')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    device='cpu' if a.check else 'cuda'
    if not a.check:
        require(a.out is not None and not a.out.exists(),'Use a fresh --out')
        torch.cuda.set_per_process_memory_fraction(.35)
    torch.manual_seed(a.seed)
    detector.SIDE=SIDE
    detector.N=SIDE//detector.S
    origin=a.night/'d_base_8201'
    require(digest(origin/'ema.pt')==INITIAL,'Expected HRSID d_base_8201')
    source=digest(Path(__file__))
    sources=base.source_hashes()
    training=digest(a.dataset/'train.json')
    start=time.perf_counter()
    sampler=TrainSampler(a.dataset,a.seed)
    net=base.load(origin).train().requires_grad_(True).to(device=device,memory_format=torch.channels_last)
    require(base.params(net)==24831154,'Unexpected detector')
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    groups=[dict(params=net.enc.parameters()),
            dict(params=[v for k,v in net.named_parameters() if not k.startswith('enc.')])]
    opt=torch.optim.AdamW(groups,lr=a.head_lr,weight_decay=.01,fused=not a.check)
    src=[p for p in net.state_dict().values() if p.is_floating_point()]
    dst=[p for p in ema.state_dict().values() if p.is_floating_point()]
    warmup=min(100,max(1,a.steps//12))
    rates=[a.backbone_lr,a.head_lr]
    steps=1 if a.check else a.steps
    trace=[];losses=[]
    print('READY',device,len(sampler.x),len(sampler.objects),steps,a.batch,flush=True)
    if not a.check:a.out.mkdir(parents=True)
    for step in range(1,steps+1):
        im,fg,ix,targets=sampler.minibatch(a.batch,device)
        gain=torch.rand((a.batch,1,1,1),device=device)*.36+.82
        x=(im.float()*gain/255.).clamp_max(1.)
        factor=step/warmup if step<=warmup else .05+.475*(1+math.cos(math.pi*(step-warmup)/(a.steps-warmup)))
        for g,rate in zip(opt.param_groups,rates):g['lr']=rate*factor
        opt.zero_grad(set_to_none=True)
        with (nullcontext() if a.check else torch.autocast('cuda',dtype=torch.bfloat16)):
            out=net(x)
        loss=detector.objective(out,fg,ix,targets)
        loss.backward()
        if step==1:
            require(net.enc.conv1.weight.grad is not None and net.enc.conv1.weight.grad.abs().sum().item()>0,
                    'No encoder gradient')
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(dst,src,max(.006,2/(step+1)))
        losses.append(float(loss.detach()))
        if step in (1,10,50,steps) or step%100==0:
            row=dict(step=step,loss=float(np.mean(losses)),grad=float(grad),lr_factor=factor,
                     elapsed=round(time.perf_counter()-start,3))
            require(math.isfinite(row['loss']),'Nonfinite loss')
            trace.append(row)
            print(row,flush=True)
            losses.clear()
    state=ema.cpu().state_dict()
    if not a.check:
        with (a.out/'ema.pt').open('xb') as f:torch.save(state,f)
        weights=torch.load(a.out/'ema.pt',map_location='cpu',weights_only=True)
    else:weights=state
    restored=base.build('base')
    restored.load_state_dict(weights,strict=True)
    require(all(torch.equal(state[k],v) for k,v in restored.state_dict().items()),'EMA roundtrip')
    require(source==digest(Path(__file__)) and sources==base.source_hashes()
            and training==digest(a.dataset/'train.json'),'Input changed')
    if a.check:
        print('CPU CHECK OK',sampler.jpg,flush=True)
        return
    report=dict(variant='base',init=INITIAL,init_receipt=digest(origin/'train.json'),source=source,
                sources=sources,supervision=sources['det_cnn.py'],train=training,split='train',jpg=sampler.jpg,
                images=len(sampler.x),boxes=len(sampler.objects),skipped_empty=sampler.empty,
                samples_seen=steps*a.batch,seed=a.seed,batch=a.batch,steps=steps,trace=trace,
                parameters=base.params(net),encoder_parameters=base.params(net.enc),backbone_unfrozen=True,
                side=SIDE,padding='native resolution centered on 800 square, zero fill',
                optimizer='AdamW',weight_decay=.01,grad_clip=5.,rates=rates,warmup=warmup,
                schedule='linear warmup, cosine to 5 percent',ema_min_update=.006,
                precision='BF16 autocast, FP32 objective',seconds=time.perf_counter()-start,
                torch=str(torch.__version__),peak_mib=torch.cuda.max_memory_reserved()//2**20,
                sha256=digest(a.out/'ema.pt'))
    save(a.out/'train.json',report)
    print('VERIFIED',report['sha256'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('dataset','night','out'):cli.add_argument('--'+key,type=Path,required=key!='out')
    cli.add_argument('--seed',type=int,default=8201)
    cli.add_argument('--steps',type=int,default=1200)
    cli.add_argument('--batch',type=int,default=8)
    cli.add_argument('--backbone-lr',type=float,default=3e-5)
    cli.add_argument('--head-lr',type=float,default=2.5e-4)
    cli.add_argument('--check',action='store_true')
    fit(cli.parse_args())
