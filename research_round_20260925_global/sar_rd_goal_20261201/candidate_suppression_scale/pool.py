"""Reproduce the frozen dual-polarization heatmap and vary suppression only."""
from pathlib import Path
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
DATA=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
sys.path.insert(0,str(HERE.parent/"dense_polar_channels"))
import train_scan as base

ORDINARY=DATA/"dense_polar_channels"
LOCAL=DATA/HERE.name/"private"
ARMS=("hard240","hard120","two_radius","before")


def keep(raw,radius):
    order=np.lexsort((raw[:,2],raw[:,1],-raw[:,0]))
    blocked=np.zeros(len(raw),dtype=bool)
    tree=cKDTree(raw[:,1:]*20)
    kept=[]
    for i in order:
        if blocked[i]:continue
        kept.append(i)
        blocked[tree.query_ball_point(raw[i,1:]*20,radius)]=True
    return np.array(kept,int)


def variants(raw):
    primary=keep(raw,240.)
    remaining=np.ones(len(raw),dtype=bool)
    remaining[primary]=False
    revised=raw.copy();revised[remaining,0]-=np.log(2.)
    order=np.lexsort((raw[:,2],raw[:,1],-raw[:,0]))
    return dict(hard240=raw[primary],hard120=raw[keep(raw,120.)],
                two_radius=revised[keep(revised,120.)],before=raw[order])


def compute(day,nets,torch):
    local=ORDINARY/day
    rows=[];count=0
    for name in base.get(local/"grid.json")["files"]:
        with np.load(local/name) as z,torch.inference_mode():
            r0,c0=z["offset"];sr,sc,h,w=z["core"];row,col=r0+sr,c0+sc
            if day in base.EARLY and base.split(day,row,col)!="cal":continue
            domain=z["domain"]
            select=np.zeros_like(domain);r,c=np.ogrid[row:row+h,col:col+w]
            select[sr:sr+h,sc:sc+w]=domain[sr:sr+h,sc:sc+w]&(base.adapt.inside(r,c) if day in base.EARLY else True)
            count+=int(select.sum())
            inp=torch.cat([torch.from_numpy(z[k][None,None]).cuda() for k in ("vh","vv")],dim=1)
            heat=torch.stack([m(inp) for m in nets]).mean(0)[0,0].cpu().numpy()
            rr,cc=base.peak_indices(heat,domain);allow=select[rr,cc]
            rr,cc=rr[allow],cc[allow]
            rows.append(np.column_stack((heat[rr,cc],r0+rr,c0+cc)))
    raw=np.concatenate(rows).astype(float)
    values=variants(raw)
    official=base.get(base.HERE/f"scan_{day}.json")
    assert count==official["cells"]
    with np.load(ORDINARY/(day+"_calls.npz")) as old:
        assert np.array_equal(values["hard240"],old["aligned"])
    cache=LOCAL/(day+".npz");stage=cache.with_suffix(".tmp.npz")
    np.savez_compressed(stage,**values);stage.replace(cache)
    return dict(searched_cells=count,area_km2=count*.0004,retained={k:len(v) for k,v in values.items()},
                exact_original_scores_coordinates_and_sort=True)


def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    torch=base.adapt.gpu_setup()
    nets=[]
    for seed in base.SEEDS:
        _,m=base.model(DATA,seed,torch)
        m.load_state_dict(torch.load(ORDINARY/f"aligned_{seed}.pt",map_location="cpu"))
        nets.append(m.cuda().eval())
    report={day:compute(day,nets,torch) for day in (*base.EARLY,*base.LATER)}
    (HERE/"blind.json").write_text(json.dumps(dict(used_references=False,dates=report),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

