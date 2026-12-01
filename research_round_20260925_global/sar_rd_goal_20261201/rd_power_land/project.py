"""Project real local Doppler power only. No echo, complex input, GRD label, or coherent image is read."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"private"
sys.path.insert(0,str(HERE.parent/"range_grid_validation"))
from validate_grid import C,precise_orbit


def project(power,grid,clock,geo,return_support=False,orbit=None):
    x=grid["xyz"]
    q=x.reshape(-1,3)
    t=np.array(clock["centres_s"])
    rank_swst=clock["rank_swst_s"]
    if orbit is None:
        orbit=precise_orbit()
    tx,vtx=orbit(t-rank_swst),orbit(t-rank_swst,1)
    nominal_rx,vrx=orbit(t),orbit(t,1)
    nw,nf,nr=power.shape
    assert len(t)==nw and 1<=nw<=255 and nf==64 and nr>=2
    assert np.issubdtype(power.dtype,np.floating)
    # Real power marginalized over frequency is the matched negative control.
    marginal=power.mean(axis=1,dtype=np.float64)
    w=np.arange(nw)
    rng=np.random.default_rng(20261201)
    permutations=np.array([rng.permutation(nf) for _ in w])
    output=np.zeros((4,len(q)))
    support=np.empty(len(q),dtype=np.uint8) if return_support else None
    for k in range(0,len(q),384):
        points=q[k:k+384]
        a=tx-points[:,None,:]
        rt=np.linalg.norm(a,axis=-1)
        delta=2*rt/C-rank_swst
        b=nominal_rx+vrx*delta[:,:,None]-points[:,None,:]
        rr=np.linalg.norm(b,axis=-1)
        tau=(rt+rr)/C
        rate=np.einsum("ijk,jk->ij",a,vtx)/rt+np.einsum("ijk,jk->ij",b,vrx)/rr
        f=-geo["carrier_hz"]*rate/C
        cols=(tau-geo["physical_range_origin_s"])*geo["fs"]
        lo=np.floor(cols).astype(int)
        valid=(lo>=0)&(lo<nr-1)
        if return_support:
            support[k:k+len(points)]=valid.sum(axis=1)
        beta=cols-lo
        lo=np.clip(lo,0,nr-2)
        for j in range(3):
            freq=(-f if j==1 else f)*clock["pri_s"]*nf+nf/2
            left=np.floor(freq).astype(int)
            frac=freq-left
            first,second=left%nf,(left+1)%nf
            if j==2:
                first,second=permutations[w,first],permutations[w,second]
            lower=(1-frac)*power[w,first,lo]+frac*power[w,second,lo]
            upper=(1-frac)*power[w,first,lo+1]+frac*power[w,second,lo+1]
            response=(1-beta)*lower+beta*upper
            output[j,k:k+len(points)]=np.sum(response*valid,axis=1)/np.maximum(valid.sum(axis=1),1)
        response=(1-beta)*marginal[w,lo]+beta*marginal[w,lo+1]
        output[3,k:k+len(points)]=np.sum(response*valid,axis=1)/np.maximum(valid.sum(axis=1),1)
    responses=output.reshape(4,*x.shape[:2]).mean(axis=1)
    if return_support:
        return responses,support.reshape(x.shape[:2]).min(axis=0)
    return responses


def main(group,step):
    power=np.load(LOCAL/f"power_{group}.npy",mmap_mode="r",allow_pickle=False)
    clock=json.loads((LOCAL/f"power_clock_{group}.json").read_text())
    coverage=json.loads((HERE/f"coverage_{group}_{step*10}.json").read_text())
    for part in coverage["parts"]:
        s=part["suffix"]
        grid=np.load(LOCAL/f"grid_{s}.npz",allow_pickle=False)
        geo=json.loads((LOCAL/f"grid_timing_{s}.json").read_text())
        values=project(power,grid,clock,geo)
        arrays={}
        for k,name in enumerate(["physical","reverse","shuffle","marginal"]):
            a=np.full(grid["mask"].shape,np.nan)
            a[grid["mask"]]=values[k]
            arrays[name]=a
        np.savez(LOCAL/f"projected_{s}.npz",**arrays)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",type=int,choices=[1,4])
    p.add_argument("step_pixels",type=int,choices=[32,12])
    a=p.parse_args()
    main(a.group,a.step_pixels)
