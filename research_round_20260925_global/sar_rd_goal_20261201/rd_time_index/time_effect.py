"""Compare ordered local RD power with reversed, collapsed, middle-frame, and full-aperture real spectra."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"private"
SOURCE=HERE.parent/"rd_power_land"
DATA=SOURCE/"private"
sys.path.insert(0,str(HERE.parent/"range_grid_validation"))
from validate_grid import C,precise_orbit

NAMES=("ordered","reversed","time_mean","middle","full_native","full_pooled")


def project(group,step):
    power=np.load(DATA/f"power_{group}.npy",mmap_mode="r")
    full=np.load(LOCAL/f"full_{group}.npy",mmap_mode="r")
    pooled=np.load(LOCAL/f"pooled_{group}.npy",mmap_mode="r")
    assert power.dtype==full.dtype==pooled.dtype==np.float32
    stationary=power.mean(axis=0,dtype=np.float64)
    clock=json.loads((DATA/f"power_clock_{group}.json").read_text())
    t=np.array(clock["centres_s"])
    base=clock["rank_swst_s"]
    orbit=precise_orbit()
    tx,vt=orbit(t-base),orbit(t-base,1)
    rx,vr=orbit(t),orbit(t,1)
    coverage=json.loads((SOURCE/f"coverage_{group}_{step*10}.json").read_text())
    for part in coverage["parts"]:
        suffix=part["suffix"]
        geo=json.loads((DATA/f"grid_timing_{suffix}.json").read_text())
        g=np.load(DATA/f"grid_{suffix}.npz")
        points=g["xyz"].reshape(-1,3)
        out=np.zeros((len(NAMES),len(points)))
        w=np.arange(len(t))
        for k in range(0,len(points),384):
            p=points[k:k+384]
            a=tx-p[:,None,:]
            ra=np.linalg.norm(a,axis=-1)
            b=rx+vr*(2*ra[:,:,None]/C-base)-p[:,None,:]
            rb=np.linalg.norm(b,axis=-1)
            tau=(ra+rb)/C
            f=-geo["carrier_hz"]/C*(np.einsum("ijk,jk->ij",a,vt)/ra+np.einsum("ijk,jk->ij",b,vr)/rb)
            col=(tau-geo["physical_range_origin_s"])*geo["fs"]
            j=np.floor(col).astype(int)
            valid=(j>=0)&(j<power.shape[2]-1)
            beta=col-j
            j=np.clip(j,0,power.shape[2]-2)
            for task,arr in enumerate((power,power,stationary,power,full,pooled)):
                nf=arr.shape[-2]
                index=f*clock["pri_s"]*nf+nf//2
                i=np.floor(index).astype(int)
                alpha=index-i
                ii=i%nf
                i1=(i+1)%nf
                if arr.ndim==3:
                    source_windows=w[::-1] if task==1 else w
                    x0,x1=arr[source_windows,ii,j],arr[source_windows,i1,j]
                    y0,y1=arr[source_windows,ii,j+1],arr[source_windows,i1,j+1]
                else:
                    x0,x1=arr[ii,j],arr[i1,j]
                    y0,y1=arr[ii,j+1],arr[i1,j+1]
                response=(1-beta)*((1-alpha)*x0+alpha*x1)+beta*((1-alpha)*y0+alpha*y1)
                if task==3:
                    out[task,k:k+len(p)]=response[:,42]*valid[:,42]
                else:
                    out[task,k:k+len(p)]=np.sum(response*valid,axis=1)/np.maximum(valid.sum(axis=1),1)
        vals=out.reshape(len(NAMES),*g["xyz"].shape[:2]).mean(axis=1)
        items={}
        for i,key in enumerate(NAMES):
            a=np.full(g["mask"].shape,np.nan)
            a[g["mask"]]=vals[i]
            items[key]=a
        # Exact primary replay distinguishes a coordinate-code error from a new-input effect.
        old=np.load(DATA/f"projected_{suffix}.npz")["physical"]
        assert np.allclose(items["ordered"],old,equal_nan=True,rtol=1e-10,atol=1e-9)
        np.savez(LOCAL/f"alternatives_{suffix}.npz",**items)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",type=int,choices=[1,4])
    p.add_argument("step_pixels",type=int,choices=[12,32])
    a=p.parse_args()
    project(a.group,a.step_pixels)
