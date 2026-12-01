"""Score two new historical sea bursts with frozen focused-SAR networks, without reading tracks."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
import shapely
from shapely.ops import unary_union
import torch

HERE=Path(__file__).resolve().parent
GROUPS=(30,33)
MODES=("true_rd","permuted_rd","true_focused","permuted_focused")
SETTINGS=("one_per_100","one_per_20","source_p50","source_p90")


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def weights(project):
    old=project/"denmark_source_transfer"
    spec=importlib.util.spec_from_file_location("frozen_focused_source",old/"model.py")
    model=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    nets=model.inference_nets()
    with np.load(old/"private/coarse_source.npz") as src:
        keep=src["held"]
        x,y=model.relative(src["power"][keep]),src["y"][keep]
    reference=read(old/"source.json")
    check={}
    for mode in model.MODES:
        p=np.mean([model.scores(net,x) for net in nets[mode]],axis=0)
        summary=model.conditional(y,p)
        assert summary==reference["ensemble"][mode]["source_holdout"]
        check[mode]=summary
    return model,nets,check


def main(project,data):
    torch.set_num_threads(2)
    model,nets,qa=weights(project)
    root=data/"norway_rd_search/private"
    cache=data/HERE.name
    cache.mkdir(exist_ok=True)
    local=defaultdict(list)
    regions={}
    grid_checks={}
    for group in GROUPS:
        folder=root/str(group)
        ready=read(HERE.parent/"norway_rd_search"/f"grid_{group}.json")
        meshes=[folder/("sea_"+part["suffix"]+".npz") for part in ready["parts"]]
        assert all(f.is_file() for f in meshes) and len(set(meshes))==len(meshes)
        assert meshes, "The independently constructed sea grids are not ready"
        domains=[]
        for i,f in enumerate(meshes):
            with np.load(f) as m:
                mask=m["mask"].astype(bool);power,focused=m["power"],m["reference"]
                xy=np.full(mask.shape+(2,),np.nan);xy[mask]=m["xy"]
                valid=mask & np.isfinite(power) & (power>0) & np.isfinite(focused) & (focused>0)
                assert np.isfinite(xy[valid]).all()
                core=ndimage.binary_erosion(valid,structure=np.ones((3,3))) & (model.ring_sum(valid.astype("i4"))>=100)
                if "core" in m:assert np.array_equal(core,m["core"])
            domain,_=model.domain_geometry(xy,core)
            domains.append(domain)
            spacings=[]
            for direction in (0,1):
                delta=np.linalg.norm(np.diff(xy,axis=direction),axis=2)
                spacings.append(float(np.nanmedian(delta)))
            assert all(108<=v<=132 for v in spacings)
            grid_checks[f"{group}_{i}"]=dict(native_search_cells=int(core.sum()),spacing_medians_m=spacings)
            for kind,field in (("rd",power),("focused",focused)):
                for mode,score in model.score_tile(field,core,nets).items():
                    peaks=core & (score==ndimage.maximum_filter(score,size=3,mode="constant",cval=-np.inf))
                    arm=mode+"_"+kind
                    for r,c in zip(*np.nonzero(peaks)):
                        local[arm].append((arm,float(score[r,c]),group,i,int(r),int(c),*xy[r,c]))
        regions[group]=unary_union(domains)
        assert regions[group].is_valid and regions[group].area>0
        (cache/f"domain_{group}.wkb").write_bytes(regions[group].wkb)
    area=unary_union(list(regions.values())).area/1e6
    caps=[int(area//100),int(area//20)]
    records=[];counts={}
    for arm_index,arm in enumerate(MODES):
        ordered=model.suppress(local[arm])
        accepted=[ordered[:cap] for cap in caps]+[[row for row in ordered if row[1]>=cut] for cut in (.5,.9)]
        counts[arm]={"local_maxima":len(local[arm]),"after_spatial_dedup":len(ordered)}
        for set_index,(setting,reports) in enumerate(zip(SETTINGS,accepted)):
            counts[arm][setting]=len(reports)
            records.extend((arm_index,set_index,row[2],row[1],*row[-2:]) for row in reports)
    out=cache/"blind.npz"
    np.savez_compressed(out,rows=np.asarray(records,dtype="f8").reshape(-1,6))
    write(HERE/"blind.json",dict(source_holdout=qa,groups=list(GROUPS),selection="prior reference presence in catalogue bursts",
        input_grids=grid_checks,area_km2=area,by_group_area={str(k):v.area/1e6 for k,v in regions.items()},caps=caps,
        emissions=counts,positions_used_in_scoring=False,blind_file_sha256=hashlib.sha256(out.read_bytes()).hexdigest()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("source","blind"));p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    args=p.parse_args()
    if args.stage=="source":
        torch.set_num_threads(2)
        _,_,check=weights(args.project)
        write(HERE/"source_check.json",check)
    else:main(args.project,args.data)
