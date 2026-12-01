"""Score fixed real-power projections only after the independent ground reference is joined."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"private"
sys.path.insert(0,str(HERE.parent/"static_land_transfer"))
from evaluate import evaluate,log_residual,r_from_stat,sufficient


def load(group,step):
    coverage=json.loads((HERE/f"coverage_{group}_{step*10}.json").read_text())
    arrays=[]
    for p in coverage["parts"]:
        suffix=p["suffix"]
        ref=log_residual(np.load(LOCAL/f"reference_{suffix}.npy"))
        data=np.load(LOCAL/f"projected_{suffix}.npz",allow_pickle=False)
        targets=[log_residual(data[n]) for n in ("physical","reverse","shuffle","marginal")]
        cols=np.load(LOCAL/f"grid_{suffix}.npz",allow_pickle=False)["cols"]
        arrays.append(([ref,*targets],cols))
    origin=min(cols.min() for _,cols in arrays)
    blockwidth=round(512/step)*step
    return [(a,(cols-origin)//blockwidth) for a,cols in arrays]


def controls(arrays,fold):
    clustered={}
    for values,blocks in arrays:
        for label in np.unique(blocks):
            if label%2!=fold:
                continue
            subset=[v[:,blocks==label] for v in values]
            mask=np.isfinite(np.array(subset)).all(axis=0)
            if mask.sum()<2:
                continue
            x=subset[0][mask]
            stats=np.array([sufficient(x,t[mask]) for t in subset[1:]])
            clustered[label]=clustered.get(label,np.zeros_like(stats))+stats
    observations=np.asarray(list(clustered.values()))
    rs=r_from_stat(observations.sum(axis=0))
    rng=np.random.default_rng(20261201+fold)
    ids=rng.integers(0,len(observations),size=(2000,len(observations)))
    bs=r_from_stat(observations[ids].sum(axis=1))
    return {n:dict(r=float(rs[i]),paired_gain_of_physical_r=float(rs[0]-rs[i]),
                   paired_block_bootstrap95=[float(v) for v in np.quantile(bs[:,0]-bs[:,i],[.025,.975])],
                   range_blocks=len(observations))
            for i,n in enumerate(["physical","frequency_sign_reversed","frequency_permuted","frequency_averaged"])}


def main(group,step):
    data=load(group,step)
    physical=[(arr[:3],blocks) for arr,blocks in data]
    metrics={}
    for i,name in enumerate(["development","held_out"]):
        metrics[name]=evaluate(physical,i)
        metrics[name]["frequency_controls"]=controls(data,i)
    for row in metrics.values():
        row["physical_frequency_r"]=row.pop("physical_phase_r")
        row["frequency_reversed_r"]=row.pop("reverse_phase_r")
    out=dict(group=group,approximate_grid_spacing_m=step*10,partitions=metrics,
             passed_both=all(v["passed"] for v in metrics.values()))
    (HERE/f"result_{group}_{step*10}.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",type=int,choices=[1,4])
    p.add_argument("step_pixels",type=int,choices=[32,12])
    a=p.parse_args()
    main(a.group,a.step_pixels)
