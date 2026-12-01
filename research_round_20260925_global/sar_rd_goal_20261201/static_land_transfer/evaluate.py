"""Compare held-out fixed-land intensities with within-range azimuth nulls and blocked uncertainty."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"static_land_2d"))
from score import log_residual


def sufficient(a,b):
    return np.array([len(a),a.sum(),b.sum(),a@a,b@b,a@b],float)


def r_from_stat(q):
    n,sx,sy,sxx,syy,sxy=np.moveaxis(q,-1,0)
    return (sxy-sx*sy/n)/np.sqrt((sxx-sx*sx/n)*(syy-sy*sy/n))


def load(step):
    files=sorted((HERE/"private").glob(f"land_{step}_*.npz"))
    assert len(files)==2
    arrays=[]
    for p in files:
        d=np.load(p)
        arrays.append(([log_residual(d[k]) for k in ("reference","positive","negative")],d["cols"]))
    origin=min(c.min() for _,c in arrays)
    blocks=round(512/step)
    return [(arr,(c-origin)//(step*blocks)) for arr,c in arrays]


def evaluate(arrays,fold):
    rng=np.random.default_rng(20261201+fold)
    stat=np.zeros(6)
    neg=np.zeros(6)
    null=np.zeros((200,6))
    offset_stats={s:{} for s in (-4,-2,-1,1,2,4)}
    for (ref,physical,reverse),blocks in arrays:
        for j,block in enumerate(blocks):
            if block%2!=fold:
                continue
            mask=np.isfinite(ref[:,j])&np.isfinite(physical[:,j])
            if mask.sum()<2:
                continue
            x,y,z=ref[mask,j],physical[mask,j],reverse[mask,j]
            st=sufficient(x,y)
            stat+=st
            neg+=sufficient(x,z)
            null[:,:5]+=st[:5]
            for k in range(200):
                null[k,5]+=x@rng.permutation(y)
            for s,values in offset_stats.items():
                indices=np.arange(len(ref))
                other=indices+s
                valid=(other>=0)&(other<len(ref))&mask
                valid&=mask[np.clip(other,0,len(ref)-1)]
                ids=indices[valid]
                if len(ids)<2:
                    continue
                a=ref[ids,j]
                y0=physical[ids,j]
                ys=physical[ids+s,j]
                mat=np.stack((sufficient(a,y0),sufficient(a,ys)))
                values[block]=values.get(block,np.zeros((2,6)))+mat
    true=float(r_from_stat(stat))
    nullr=r_from_stat(null)
    offsets={}
    for s,values in offset_stats.items():
        independent=np.asarray(list(values.values()))
        n=len(independent)
        # Resample geographic range blocks as pairs, preserving the spatial dependence inside each block.
        ids=rng.integers(0,n,size=(2000,n))
        both=r_from_stat(independent.sum(axis=0))
        bootstrap=r_from_stat(independent[ids].sum(axis=1))
        diff=bootstrap[:,0]-bootstrap[:,1]
        offsets[str(s)]=dict(paired_cells=int(independent[:,0,0].sum()), blocks=n,
            aligned_r=float(both[0]),shifted_r=float(both[1]),difference=float(both[0]-both[1]),
            block_bootstrap_percentile95=[float(v) for v in np.quantile(diff,[.025,.975])])
    p99=float(np.quantile(nullr,.99))
    return dict(land_cells=int(stat[0]),physical_phase_r=true,reverse_phase_r=float(r_from_stat(neg)),
         null_p99=p99,randomization_p_one_sided=float((1+(nullr>=true).sum())/201),
         passed=bool(true>=.20 and true>p99),zero_vs_azimuth_shifts=offsets)


def main(step):
    arrays=load(step)
    metrics={name:evaluate(arrays,fold) for fold,name in enumerate(["development","held_out"])}
    resolved={}
    for n in (1,2,4):
        lower=[v["zero_vs_azimuth_shifts"][str(s)]["block_bootstrap_percentile95"][0] for v in metrics.values() for s in (-n,n)]
        resolved[str(n*step*10)]=bool(min(lower)>0)
    result=dict(group="next chronological full IW3, index 4", grid_spacing_m_approx=step*10,
         partitions=metrics,both_partitions_pass=all(v["passed"] for v in metrics.values()),
         robust_separation_from_imposed_offset_m=resolved,
         scope="Pairwise sensitivity to imposed static-scene azimuth translations under one observation; not an absolute accuracy bound.")
    (HERE/f"result_{step*10}.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("step_pixels",type=int,choices=[12,32])
    main(p.parse_args().step_pixels)
