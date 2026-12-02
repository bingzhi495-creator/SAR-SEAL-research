"""Recover raw paired power windows and exact individual seed scores only at the existing proposals."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import torch
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
sys.path.insert(0,str(HERE.parent/"dense_polar_channels"))
from train_scan import EARLY,LATER,SEEDS,adapt,model,get,put

OFFSETS=np.stack(np.mgrid[-3:4,-3:4],axis=-1).reshape(49,2)

def top_mass(rows,n):
    cutoff=np.sort(rows,axis=1)[:,-n,None]
    above=rows>cutoff; tied=rows==cutoff
    return above+tied*((n-above.sum(axis=1))/tied.sum(axis=1))[:,None]

def spatial(a,b):
    ranks=[(v[:,None,:]<v[:,:,None]).sum(2)+.5*(v[:,None,:]==v[:,:,None]).sum(2)+.5 for v in (a,b)]
    x,y=[v-v.mean(axis=1,keepdims=True) for v in ranks]
    denom=np.sqrt((x*x).sum(1)*(y*y).sum(1))
    corr=np.divide((x*y).sum(1),denom,out=np.zeros(len(x)),where=denom>0)
    tops=[top_mass(v,5) for v in (a,b)]
    overlap=np.minimum(*tops).sum(1)/5
    # Top quarter of 49, rounded upward to 13 cells; ties share the boundary mass.
    centroids=[np.sum(top_mass(v,13)[:,:,None]*OFFSETS[None,:,:],axis=1)/13 for v in (a,b)]
    separation=np.linalg.norm(centroids[0]-centroids[1],axis=1)*20
    diff=b-a
    mad=np.median(np.abs(diff-np.median(diff,axis=1,keepdims=True)),axis=1)
    return np.column_stack((corr,overlap,separation,mad))

def features(a,b):
    common=[];extra=[]
    for v in (a,b):
        p10,p25,med,p75,p90=np.percentile(v,[10,25,50,75,90],axis=1)
        common.extend((med,p90,p75-p25,v.max(1)))
        extra.extend((p10,v.mean(1)))
    rotated=np.rot90(b.reshape(-1,7,7),axes=(1,2)).reshape(-1,49)
    assert np.array_equal(np.sort(b,axis=1),np.sort(rotated,axis=1))
    return np.column_stack((*common,*extra)),np.column_stack((*common,spatial(a,b))),np.column_stack((*common,spatial(a,rotated)))

def load_raw(data,day):
    if day in EARLY:
        stage=ROOT/("combined_rd_models" if day==EARLY[0] else "teacher_direct_rd")/"private"/day/"raw"
        return tuple(np.load(stage/f"{pol}_dB.npy",mmap_mode="r") for pol in ("VH","VV"))
    return (np.load(data/"dense_later_replay"/day/"cells10.npy",mmap_mode="r"),
            np.load(data/"dense_polar_channels"/day/"vv10.npy",mmap_mode="r"))

def read_bands(maps,xy,early):
    rows,cols=(xy[:,None,:]+OFFSETS[None,:,:]).transpose(2,0,1)
    bands=[]
    for j,src in enumerate(maps):
        value=0.
        for dr,dc in ((0,0),(0,1),(1,0),(1,1)):
            sample=src[rows*2+dr,cols*2+dc]
            if not early and j==0:
                assert np.all(sample[:,:,0]>0)
                v=sample[:,:,1].astype(float)
            elif not early:
                assert np.all(sample>0)
                v=sample.astype(float)-2048
            else:
                assert np.all(sample!=-32768)
                v=sample.astype(float)
            assert np.isfinite(v).all()
            value+=10**(v/10)
        bands.append(10*np.log10(value/4))
    return bands

def original(data,day,scope):
    if scope=="train":
        path=data/"peak_aligned_identity"/f"{day}_blind.npz";key="calls"
    else:
        suffix="_sub" if scope=="sub" else ""
        path=data/"dense_identity_heads"/f"{day}{suffix}_calls.npz";key="ordinary"
    with np.load(path) as f:
        return f[key]

def extract(data,day):
    adapt.gpu_setup()
    if day in LATER:
        assert (HERE/"thresholds.json").is_file()
    src=data/"dense_polar_channels"/day
    scopes=("train","full") if day in EARLY else ("full","sub")
    calls={s:original(data,day,s) for s in scopes}
    points,inv=np.unique(np.vstack([v[:,1:] for v in calls.values()]).astype(int),axis=0,return_inverse=True)
    blocks=defaultdict(list)
    for j,(y,x) in enumerate(points):
        blocks[adapt.tile_name(y,x)].append(j)
    out=np.zeros((len(points),3,12),float)
    pair=np.empty((len(points),2),float)
    valid=np.zeros(len(points),bool)
    nets=[]
    for seed in SEEDS:
        _,net=model(data,seed,torch)
        net.load_state_dict(torch.load(src.parent/f"aligned_{seed}.pt",map_location="cpu"))
        nets.append(net.cuda().eval())
    raw=load_raw(data,day)
    for name,indices in blocks.items():
        indices=np.asarray(indices,int)
        with np.load(src/name) as z, torch.inference_mode():
            offset=z["offset"]; rc=points[indices]-offset
            a,b=rc.T;mask=z["domain"]
            assert mask[a,b].all()
            inp=torch.from_numpy(np.stack((z["vh"],z["vv"]))[None]).cuda()
            for k,net in enumerate(nets):
                pair[indices,k]=net(inp)[0,0].cpu().numpy()[a,b]
            r,c=(rc[:,None,:]+OFFSETS[None,:,:]).transpose(2,0,1)
            inside=(r>=0)&(r<mask.shape[0])&(c>=0)&(c<mask.shape[1])
            ok=(inside&mask[r.clip(0,mask.shape[0]-1),c.clip(0,mask.shape[1]-1)]).all(1)
            selected=indices[ok]
            if len(selected):
                vh,vv=read_bands(raw,points[selected],day in EARLY)
                out[selected]=np.stack(features(vh,vv),axis=1)
                valid[selected]=True
    assert np.isfinite(out).all() and np.isfinite(pair).all()
    output={};stats={};start=0
    for s,bank in calls.items():
        ix=inv[start:start+len(bank)]
        start+=len(bank)
        observed=pair[ix]
        expected=np.mean(observed.astype("f4"),axis=1)
        err=float(np.max(abs(expected-bank[:,0])))
        assert np.array_equal(expected,bank[:,0]),err
        assert np.array_equal(points[ix],bank[:,1:])
        output.update({f"{s}_features":out[ix],f"{s}_seed_logits":observed,
                       f"{s}_valid":valid[ix],f"{s}_calls":bank})
        width=np.ptp(observed,axis=1)
        stats[s]=dict(candidates=len(bank),joint_complete=int(valid[ix].sum()),
            individually_reconstructed_average_logit_max_error=err,
            seed_logit_width_quantiles=np.percentile(width,[0,25,50,75,100]).tolist())
    np.savez_compressed(data/HERE.name/f"features_{day}.npz",**output)
    put(HERE/f"support_{day}.json",stats)
    print(day,stats,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("early","late"))
    p.add_argument("data",type=Path)
    a=p.parse_args()
    for date in EARLY if a.part=="early" else LATER:
        extract(a.data,date)

