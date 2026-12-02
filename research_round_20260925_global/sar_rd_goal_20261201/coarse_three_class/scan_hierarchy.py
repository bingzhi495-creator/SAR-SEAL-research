"""Lock two-head and matched-control model outputs across unchanged Scandinavian historical sea grids."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import os
import sys

import numpy as np
import torch
from shapely import from_wkb
from shapely.ops import unary_union

from fit_hierarchy import HERE,MODES,SEEDS,network,scores
sys.path.insert(0,str(HERE.parent/"finnish_independent_sea"))
from blind import neural_peaks,apply_rules
from select_area import read,write


def run(project,data,region):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project);os.environ["SAR_RD_DATA_ROOT"]=str(data)
    sys.path.insert(0,str(HERE.parent/"coarse_sea_training"))
    from train import prior
    torch.set_num_threads(2)
    adapter=SimpleNamespace(relative=prior.relative,scores=scores)
    cache=data/HERE.name
    models={}
    for m in MODES:
        models[m]=[]
        for s in SEEDS:
            net=network()
            net.load_state_dict(torch.load(cache/f"{m}_{s}.pt",map_location="cpu",weights_only=True))
            models[m].append(net.eval())
    src=read(HERE/"source.json")["results"]
    thresholds={m+"_"+c:{"source":src[m]["threshold"]} for m in MODES for c in ("rd","focused")}
    if region=="norway":
        base="norway_rd_search"
        cohorts={"full":[30,33]}
        known_area={"full":read(HERE.parent/"norway_focused_cnn/blind.json")["area_km2"]}
    else:
        base="finnish_full_water"
        frozen=read(HERE.parent/base/"blind.json")["cohorts"]
        cohorts={k:x["groups"] for k,x in frozen.items()}
        known_area={k:x["area_km2"] for k,x in frozen.items()}
    groups=sorted({g for ids in cohorts.values() for g in ids})
    peaks={};domains={}
    for g in groups:
        module="finnish_independent_sea" if region=="finland" and g==3 else base
        root=data/module/"private"
        qr=read(HERE.parent/module/f"grid_{g}.json")
        domains[g]=from_wkb((root/f"domain_{g}.wkb").read_bytes())
        bag=defaultdict(list)
        for i,part in enumerate(sorted(qr["parts"],key=lambda p:p["suffix"])):
            with np.load(root/str(g)/("sea_"+part["suffix"]+".npz")) as z:
                mask=z["mask"];core=z["core"]
                if not core.any():continue
                xy=np.full(mask.shape+(2,),np.nan);xy[mask]=z["xy"]
                for ch,k in (("rd","power"),("focused","reference")):
                    for key,rr in neural_peaks(z[k],core,xy,models,adapter,i,g,ch):bag[key].extend(rr)
        peaks[g]=bag
    result={}
    for name,ids in cohorts.items():
        merged=defaultdict(list)
        for g in ids:
            for arm,rows in peaks[g].items():merged[arm].extend(rows)
        km=unary_union([domains[g] for g in ids]).area/1e6
        assert abs(km-known_area[name])<1e-6
        counts,arrays=apply_rules(km,merged,thresholds)
        dest=cache/f"{region}_{name}.npz"
        temp=dest.with_suffix(".part.npz");np.savez_compressed(temp,**arrays);temp.replace(dest)
        result[name]=dict(groups=ids,area_km2=km,caps=[int(km//100),int(km//20)],reports=counts,
                          file_sha256=sha256(dest.read_bytes()).hexdigest())
    write(HERE/f"{region}_blind.json",dict(cohorts=result,trained_only_on_earlier_focused=True,reference_read_in_scan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    p.add_argument("region",choices=("norway","finland"));a=p.parse_args();run(a.project,a.data,a.region)
