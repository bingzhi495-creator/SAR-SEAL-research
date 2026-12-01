"""Enumerate all eligible blind-grid centres in bounded batches and verify the registered random panels."""
import argparse
import numpy as np
from scipy.spatial import cKDTree
from background import OUT,OLD,NEW,OPS,CHANS,grid,source,read,save,ready


def run(i):
    base,folder=source(i)
    sample=read(OUT/f"background_{i}.json")
    n=sample["eligible_sea_lattice"]
    panel=np.zeros(n,bool)
    chosen=np.random.default_rng(20261201+31*i).choice(n,min(2048,n),replace=False)
    panel[chosen]=True
    totals=np.zeros((2,4),int)
    registered=np.zeros((2,4),int)
    if n:
        xy,fields=grid(i,12,base,folder)
        tree=cKDTree(xy)
        channels=np.stack([fields[c,op] for op in OPS for c in CHANS])
        for lo in range(0,n,256):
            block=xy[lo:lo+256]
            neighbours=tree.query_ball_point(block,2500)
            for t,indices in enumerate(neighbours):
                idx=t+lo
                indices=np.asarray(indices,int)
                mask=np.linalg.norm(xy[indices]-xy[idx],axis=1)>=750
                bg=channels[:,indices[mask]]
                center=channels[:,idx,None]
                count=np.isfinite(bg).sum(1)
                eligible=np.isfinite(center[:,0])&(count>=16)
                # Same midrank as the registered scorer, multiplying through by 2n.
                twice_rank=2*(bg<center).sum(1)+(bg==center).sum(1)
                high=10*twice_rank>=19*count
                for k in range(2):
                    j=2*k
                    if eligible[j] and eligible[j+1]:
                        row=np.array([1,high[j],high[j+1],high[j]&high[j+1]],int)
                        totals[k]+=row
                        if panel[idx]:
                            registered[k]+=row
    result={}
    for k,op in enumerate(OPS):
        exp=sample["operators"][op]["sea"]
        if registered[k].tolist()!=[exp["n"],*exp["high"]]:
            raise ValueError("Census failed the exact frozen-sample count replay")
        out=totals[k].tolist()
        result[op]=dict(evaluable=out[0],high_counts=out[1:],fraction=[v/out[0] for v in out[1:]] if out[0] else None,
                        random_panel_recomputed=registered[k].tolist())
    save(OUT/f"census_{i}.json",dict(group=i,raw_eligible_grid=n,channels=["RD","focused","both"],operators=result))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("groups",type=int,nargs="*")
    for group in (p.parse_args().groups or (*OLD,*NEW)):
        if group not in (*OLD,*NEW):
            raise ValueError("Unexpected group")
        if ready(group) and (OUT/f"background_{group}.json").exists() and not (OUT/f"census_{group}.json").exists():
            run(group)
            print(group,flush=True)
