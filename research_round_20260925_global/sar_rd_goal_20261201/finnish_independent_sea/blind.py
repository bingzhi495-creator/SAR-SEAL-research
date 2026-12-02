"""Apply frozen source models to one independent, geometry-selected Finnish VV segment."""
import argparse
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from shapely.ops import unary_union
import torch

from select_area import HERE,read,write


def neural_peaks(field,core,xy,models,prior,part,group,channel):
    y,x=np.nonzero(core)
    windows=np.lib.stride_tricks.sliding_window_view(field,(3,3))
    scores={m:np.full(core.shape,-np.inf) for m in models}
    for j in range(0,len(y),16384):
        rr,cc=y[j:j+16384],x[j:j+16384]
        patches=prior.relative(windows[rr-1,cc-1])
        for mode,nets in models.items():
            scores[mode][rr,cc]=np.mean([prior.scores(n,patches) for n in nets],axis=0)
    for mode,score in scores.items():
        arm=mode+"_"+channel
        selected=core & (score==ndimage.maximum_filter(score,size=3,mode="constant",cval=-np.inf))
        yield arm,[(arm,float(score[r,c]),group,part,int(r),int(c),*xy[r,c]) for r,c in zip(*np.nonzero(selected))]


def frozen_models(project,data):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    os.environ["SAR_RD_DATA_ROOT"]=str(data)
    sys.path.insert(0,str(HERE.parent/"coarse_sea_training"))
    from train import MODES,prior,get_network
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    torch.set_num_threads(2)
    nets={m:[get_network(m,s) for s in prior.SEEDS] for m in MODES}
    source=read(HERE.parent/"coarse_sea_training/source.json")["modes"]
    classical=read(project/"october_independent_pass/workpoints.json")["vv_cutoffs"]
    thresholds={m+"_"+c:{"source":source[m]["threshold"]} for m in MODES for c in ("rd","focused")}
    for c in ("rd","focused","permuted_rd","constant"):
        t=classical["focused" if c=="focused" else "rd"]
        thresholds["classical_"+c]={"z4":4,"vv_strict":t["strict"]}
    return prior,nets,thresholds


def search_group(group,manifest,pm,prior,nets):
    from search import search_tile
    assert manifest["used_references"] is False
    areas=[];peaks=defaultdict(list);cells=0
    for pi,s in enumerate(sorted(manifest["parts"],key=lambda s:s["suffix"])):
        path=pm/str(group)/("sea_"+s["suffix"]+".npz")
        region,_,detail,standard=search_tile(path,group,pi)
        assert detail["searched_cells"]==s["search_core"]
        areas.append(region);cells+=s["search_core"]
        for row in standard:
            arm="classical_"+row[0];peaks[arm].append((arm,*row[1:]))
        with np.load(path,allow_pickle=False) as z:
            core=z["core"];mask=z["mask"];xy=np.full(mask.shape+(2,),np.nan);xy[mask]=z["xy"]
            assert np.isfinite(xy[core]).all() and core.sum()==s["search_core"]
            if not core.any():
                continue
            for ch,key in (("rd","power"),("focused","reference")):
                for mode,rows in neural_peaks(z[key],core,xy,nets,prior,pi,group,ch):peaks[mode].extend(rows)
    domain=unary_union(areas)
    assert domain.is_valid
    return domain,cells,peaks


def apply_rules(km,peaks,thresholds):
    from search import suppress
    counts={};arrays={}
    for arm,cutoffs in thresholds.items():
        ordered=suppress(peaks[arm])
        sets={"low":ordered[:int(km//100)],"medium":ordered[:int(km//20)]}
        for mode,value in cutoffs.items():
            if value is not None:sets[mode]=[p for p in ordered if p[1]>=value]
        counts[arm]={"detected":{},"thresholds":cutoffs,"local_peaks":len(peaks[arm]),"after_nms":len(ordered)}
        for mode,rows in sets.items():
            arrays[arm+"__"+mode]=np.array([[a[2],a[1],*a[-2:]] for a in rows],dtype=float).reshape(-1,4)
            counts[arm]["detected"][mode]=len(rows)
    return counts,arrays


def run(project,data):
    prior,nets,thresholds=frozen_models(project,data)
    group=read(HERE/"extension.json")["selection"]["group"]
    pm=data/HERE.name/"private"
    domain,cells,peaks=search_group(group,read(HERE/f"grid_{group}.json"),pm,prior,nets)
    km=domain.area/1e6
    assert km>0
    (pm/f"domain_{group}.wkb").write_bytes(domain.wkb)
    counts,arrays=apply_rules(km,peaks,thresholds)
    dest=pm/"blind.npz"
    np.savez_compressed(dest.with_suffix(".partial.npz"),**arrays)
    dest.with_suffix(".partial.npz").replace(dest)
    write(HERE/"blind.json",dict(group=group,area_km2=km,core_cells=cells,reports=counts,
           searched_without_ship_reference=True,primary="sea_background_rd__source",
           caps=[int(km//100),int(km//20)],blind_sha256=sha256(dest.read_bytes()).hexdigest(),
           domain_sha256=sha256((pm/f"domain_{group}.wkb").read_bytes()).hexdigest()))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();run(a.project,a.data)
