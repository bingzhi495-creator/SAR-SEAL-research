"""Compare alternative time representations against the preselected same-pass land references."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from time_effect import HERE,LOCAL,SOURCE,DATA,NAMES
sys.path.insert(0,str(HERE.parent/"static_land_transfer"))
from evaluate import log_residual,r_from_stat,sufficient


def main(group,step):
    cat=json.loads((SOURCE/f"coverage_{group}_{step*10}.json").read_text())
    slices=[]
    for part in cat["parts"]:
        suffix=part["suffix"]
        p=np.load(LOCAL/f"alternatives_{suffix}.npz")
        cols=np.load(DATA/f"grid_{suffix}.npz")["cols"]
        ref=log_residual(np.load(DATA/f"reference_{suffix}.npy"))
        slices.append((ref,[log_residual(p[k]) for k in NAMES],cols))
    origin=min(cols.min() for _,_,cols in slices)
    result={}
    for fold,side in enumerate(("development","held_out")):
        block_stats={}
        null_xy=np.zeros((200,len(NAMES)))
        rng=np.random.default_rng(20261201+fold)
        for ref,alts,cols in slices:
            blocks=(cols-origin)//(step*round(512/step))
            for j,block in enumerate(blocks):
                if block%2!=fold:
                    continue
                masks=np.isfinite(ref[:,j])
                for val in alts:
                    masks&=np.isfinite(val[:,j])
                if masks.sum()<2:
                    continue
                x=ref[masks,j]
                ys=np.stack([v[masks,j] for v in alts],axis=1)
                # Permute azimuth jointly for all alternatives on identical supports.
                perms=np.array([rng.permutation(x) for _ in range(200)])
                null_xy+=perms@ys
                item=np.array([sufficient(x,y) for y in ys.T])
                block_stats[block]=block_stats.get(block,np.zeros_like(item))+item
        independent=np.asarray(list(block_stats.values()))
        stat=independent.sum(axis=0)
        obs=r_from_stat(stat)
        null=np.broadcast_to(stat,(200,*stat.shape)).copy()
        null[:,:,5]=null_xy
        null99=np.quantile(r_from_stat(null),.99,axis=0)
        ids=rng.integers(0,len(independent),size=(2000,len(independent)))
        bootstrap=r_from_stat(independent[ids].sum(axis=1))
        result[side]={name:dict(r=float(obs[i]),cells=int(stat[i,0]),null_p99=float(null99[i]),
            reaches_threshold=bool(obs[i]>=.20 and obs[i]>null99[i]),ordered_minus_this_r=float(obs[0]-obs[i]),
            block_paired95=[float(x) for x in np.quantile(bootstrap[:,0]-bootstrap[:,i],[.025,.975])])
            for i,name in enumerate(NAMES)}
    output=dict(group=group,grid_spacing_m_approx=step*10,partitions=result)
    (HERE/f"result_{group}_{step*10}.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",type=int,choices=[1,4])
    p.add_argument("step",type=int,choices=[12,32])
    a=p.parse_args()
    main(a.group,a.step)
