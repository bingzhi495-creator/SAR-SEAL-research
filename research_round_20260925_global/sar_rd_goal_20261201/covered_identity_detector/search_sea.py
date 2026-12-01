"""Replay the registered checkpoints over every shared sea tile and its independent subdomain."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from covered import HERE,FIXED,EARLY,LATER,SEEDS,STOPS,ARMS,LEGACY,adapt,split,get,put,load,ship_score
import importlib.util
_spec=importlib.util.spec_from_file_location("original_identity_search",LEGACY/"search.py")
_search=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_search)
compress,peak_indices=_search.compress,_search.peak_indices
from identity_data import ROOT, POLAR

def predict(data,day,fixed=False):
    adapt.gpu_setup()
    src=data/"dense_polar_channels"/day
    early=day in EARLY
    folder=FIXED if fixed else HERE
    steps=(192,) if fixed else STOPS
    arms=ARMS[:2] if fixed else ARMS
    if not early and not (folder/"thresholds.json").is_file():raise RuntimeError("July thresholds must exist")
    nets={(i,k,s):load(data,k,s,i,fixed=fixed) for i in steps for k in arms for s in SEEDS}
    ext=np.load(data/"multidate_dense_control"/(day+"_domain.npz")) if not early else None
    full=defaultdict(list);sub=defaultdict(list)
    cells=nc=0
    for filename in get(src/"grid.json")["files"]:
        with np.load(src/filename) as f,torch.inference_mode():
            ro,co=f["offset"];sr,sc,h,w=f["core"]
            r,c=ro+sr,co+sc
            if early and split(day,r,c)!="cal":continue
            dom=f["domain"]
            region=np.s_[sr:sr+h,sc:sc+w]
            mask=np.zeros_like(dom)
            rr,cc=np.ogrid[r:r+h,c:c+w]
            mask[region]=dom[region]&(adapt.inside(rr,cc) if early else True)
            cells+=int(mask.sum())
            if not early:
                inner=np.zeros_like(dom);inner[region]=ext[filename[:-4]]
                assert not (inner&~mask).any()
                nc+=int(inner.sum())
            x=torch.from_numpy(np.stack((f["vh"],f["vv"]))[None]).cuda()
            fields={}
            for step in steps:
                for arm in arms:
                    ensemble=[];obj_scores=[]
                    for seed in SEEDS:
                        obj,identity=nets[step,arm,seed](x)
                        score=ship_score(obj,identity,arm in ("true","shuffled"))
                        ensemble.append(score)
                        if arm=="true":obj_scores.append(ship_score(obj,identity,False))
                        if step==STOPS[-1] and arm in ("true","shuffled"):
                            fields[f"{arm}_{step}_{seed}"]=score
                    fields[f"{arm}_{step}"]=torch.stack(ensemble).mean(0)
                    if arm=="true":fields[f"true_center_{step}"]=torch.stack(obj_scores).mean(0)
            for method,s in fields.items():
                z=s[0,0].cpu().numpy()
                a,b=peak_indices(z,dom)
                ok=mask[a,b];a,b=a[ok],b[ok]
                found=np.column_stack((z[a,b],a+ro,b+co))
                full[method].append(found)
                if not early:sub[method].append(found[inner[a,b]])
    assert cells==get(POLAR/f"scan_{day}.json")["cells"]
    info=dict(cells=cells,area_km2=cells*.0004,isolated_cells=None if early else nc,
           isolated_area_km2=None if early else nc*.0004)
    if ext is not None:
        ext.close()
        assert nc==get(ROOT/"multidate_dense_control/geography.json")["later_subdomains"][day]["cells"]
    for suffix,rows in (("",full),("_sub",sub)):
        if suffix and early:continue
        calls=compress(rows)
        with np.load(data/LEGACY.name/f"{day}{suffix}_calls.npz") as old:calls["ordinary"]=old["ordinary"]
        assert all(np.isfinite(v).all() and (np.diff(v[:,0])<=0).all() for v in calls.values())
        np.savez_compressed(data/folder.name/f"{day}{suffix}_calls.npz",**calls)
        info["calls"+suffix]={k:len(v) for k,v in calls.items()}
    put(folder/f"scan_{day}.json",info)
    print(day, cells, nc,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path)
    p.add_argument("day",choices=(*EARLY,*LATER));p.add_argument("--fixed",action="store_true")
    a=p.parse_args();predict(a.data,a.day,a.fixed)

