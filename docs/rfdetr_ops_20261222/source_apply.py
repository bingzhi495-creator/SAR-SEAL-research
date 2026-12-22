"""Apply the FIT-only heads to cached masks without reading DEV ground truth."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from pycocotools import mask
import torch
from source_data import SIDE, sdf
from source_heads import SourceHead, modules, ARMS


@torch.no_grad()
def infer(a,tag,arm,ops,seed,data):
    folder=a.work/str(seed)/arm
    dst=folder/(tag+'.npz')
    if not dst.exists():
        net=SourceHead(ops,arm).eval()
        net.load_state_dict(torch.load(folder/'head.pt',map_location='cpu',weights_only=True),strict=True)
        packs=[net(t) for t in data.split(32)]
        delta,quality=[torch.cat(v).numpy() for v in zip(*packs)]
        assert np.isfinite(delta).all() and np.isfinite(quality).all()
        with dst.open('xb') as f:
            np.savez(f,delta=delta,quality=quality)
        return delta,quality
    with np.load(dst) as d:
        delta,quality=d['delta'],d['quality']
    assert delta.shape==(len(data),SIDE,SIDE) and quality.shape==(len(data),)
    assert np.isfinite(delta).all() and np.isfinite(quality).all()
    return delta,quality


def encode(seg,left,top,side,delta,alpha):
    # Apply the displacement in native units, with the original mask as exact zero.
    im=mask.decode(seg)
    sl=np.s_[top:top+side,left:left+side]
    sd=sdf(np.pad(im[sl],1))[1:-1,1:-1]
    moved=sd+alpha*cv2.resize(delta,(side,side))*side/SIDE>0
    if not moved.any() or np.array_equal(moved,im[sl]):
        return None
    im[sl]=moved
    result=mask.encode(np.asfortranarray(im))
    result['counts']=result['counts'].decode('ascii')
    return result


def export(a):
    torch.set_num_threads(a.threads)
    ops=modules(a.source)
    base=json.loads(a.base.read_bytes())
    with np.load(a.work/(a.tag+'.npz')) as pack:
        ids,coords=pack['ids'].tolist(),pack['regions'].tolist()
        data=torch.from_numpy(pack['x'])
    assert len(ids)==len(coords)==len(data) and ids==sorted(set(ids))
    scores=np.array([base[i]['score'] for i in ids])
    assert np.allclose(scores,data[:,4,0,0].numpy(),atol=1.e-7,rtol=0)
    preds={}
    for arm in a.arms:
        t=time.perf_counter()
        outputs=[]
        for seed in a.seeds:
            pred=infer(a,a.tag,arm,ops,seed,data)
            outputs.append(pred)
            if a.individual:
                preds[arm+str(seed)]=pred
        preds[arm]=tuple(np.mean(v,axis=0) for v in zip(*outputs))
        print('loaded',arm,len(ids),round(time.perf_counter()-t,2),flush=True)
    if a.pool:
        preds['pool']=tuple(np.mean(v,axis=0) for v in zip(*[preds[n] for n in a.arms]))
    with a.changes.open('x',encoding='utf-8') as stream:
        for name,(d,q) in preds.items():
            for alpha in a.alphas:
                masks=([encode(base[i]['segmentation'],*c,delta,alpha)
                        for i,c,delta in zip(ids,coords,d)] if alpha else [None]*len(ids))
                for beta in a.betas:
                    if alpha==beta==0:
                        continue
                    adjusted=((1-beta)*scores+beta*q).tolist() if beta else [None]*len(ids)
                    edits=[[i,s,r] for i,s,r in zip(ids,adjusted,masks) if r is not None or s is not None]
                    key=f'{name}_m{alpha:g}_q{beta:g}'
                    row=dict(name=key,edits=edits)
                    stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    print(key,len(edits),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','work','base','changes']:
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--tag',default='share')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seeds',nargs='+',type=int,default=[5217,5218])
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--alphas',nargs='+',type=float,default=[0,.5,1])
    p.add_argument('--betas',nargs='+',type=float,default=[0,.25])
    p.add_argument('--individual',action='store_true')
    p.add_argument('--pool',action='store_true')
    export(p.parse_args())
