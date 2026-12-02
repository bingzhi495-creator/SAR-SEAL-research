"""Freeze and match identical-support classical and pretrained short-aperture detections."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from shapely import from_wkb
from shapely.geometry import Point
from shapely.ops import unary_union
import torch

from project_complex import ROOT,DATA,HERE,read,write
sys.path.insert(0,str(HERE.parent/"finnish_independent_sea"))
from blind import neural_peaks,frozen_models
from search import domain_geometry,ring_sum,score_grid,suppress

CLASSICAL=("focused","original_85","coherent64","coherent128","inverse128","fixed_range128","matched_power64")
CNN=("original_85","matched_power64","coherent128","inverse128")


def run():
    old=read(ROOT/"october_independent_pass/domain.json")
    prior,models,trained_cutoffs=frozen_models(ROOT,DATA)
    model={"sea_background":models["sea_background"]}
    threshold=trained_cutoffs["sea_background_rd"]["source"]
    torch.set_num_threads(2)
    private=DATA/HERE.name/"private"
    peaks=defaultdict(list);areas={};cells=0;per_group={}
    for g in old["groups"]:
        parts=read(HERE/f"group_{g}.json")
        assert not parts["used_positions"] and parts["recorded_pulses"]==1410
        region=[]
        per_group[str(g)]=0
        for i,key in enumerate(sorted(parts["images"])):
            filename=private/str(g)/f"fields_{key}.npz"
            with np.load(filename,allow_pickle=False) as z:
                valid,core=z["mask"],z["core"]
                xy=np.full((*valid.shape,2),np.nan);xy[valid]=z["xy"]
                area,_=domain_geometry(xy,core)
                assert int(core.sum())==parts["images"][key]["core"]
                cells+=core.sum()
                per_group[str(g)]+=int(core.sum())
                if not core.any():continue
                count=ring_sum(valid.astype("i4"))
                region.append(area)
                for method in CLASSICAL:
                    score=score_grid(z[method],valid,core,count)
                    keep=core & (score>0) & (score==ndimage.maximum_filter(score,3,mode="constant",cval=-np.inf))
                    arm="z_"+method
                    peaks[arm].extend((arm,float(score[r,c]),g,i,int(r),int(c),*xy[r,c]) for r,c in zip(*np.nonzero(keep)))
                for method in CNN:
                    for arm,rows in neural_peaks(z[method],core,xy,model,prior,i,g,method):
                        peaks[arm].extend(rows)
        areas[g]=unary_union(region)
        (private/f"domain_{g}.wkb").write_bytes(areas[g].wkb)
    area=unary_union(list(areas.values())).area/1e6
    assert area>0
    summary={};arrays={}
    for k,rows in sorted(peaks.items()):
        order=suppress(rows)
        cutoff=4. if k.startswith("z_") else threshold
        bins={"low56":order[:56],"medium280":order[:280],"fixed_cutoff":[v for v in order if v[1]>=cutoff]}
        for name,group in bins.items():
            arrays[k+"__"+name]=np.asarray([(a[2],a[1],*a[-2:]) for a in group],dtype=float).reshape(-1,4)
        summary[k]=dict(local_peaks=len(rows),distinct_after_240m=len(order),threshold=cutoff,
                        evaluations={key:len(v) for key,v in bins.items()})
    path=private/"blind.npz"
    np.savez_compressed(path,**arrays)
    write(HERE/"blind.json",dict(effective_common_footprint_km2=area,scoreable_interior_centers=int(cells),
         scoreable_by_group=per_group,arms=summary,used_reference=False,
         private_coordinates_sha256=sha256(path.read_bytes()).hexdigest(),
         domain_sha256={str(g):sha256((private/f"domain_{g}.wkb").read_bytes()).hexdigest() for g in areas}))


def assess():
    sys.path.insert(0,str(HERE.parent/"october_motion_diagnostic"))
    from physical import read_historical
    from associate import associate
    private=DATA/HERE.name/"private"
    rec=read(HERE/"blind.json")
    path=private/"blind.npz"
    assert not rec["used_reference"] and sha256(path.read_bytes()).hexdigest()==rec["private_coordinates_sha256"]
    masks={}
    for g,s in rec["domain_sha256"].items():
        raw=(private/f"domain_{g}.wkb").read_bytes()
        assert sha256(raw).hexdigest()==s
        masks[int(g)]=from_wkb(raw)
    _,sites,_,_=read_historical()
    base={k:{s.group:s.xy for s in group if masks[s.group].covers(Point(*s.xy))} for k,group in sites.items()}
    base={k:v for k,v in base.items() if v}
    transformed={k:{s.group:s.project_delta(s.delta(s.en)) for s in sites[k] if s.group in v} for k,v in base.items()}
    assert len(base)<=14
    tables={}
    with np.load(path,allow_pickle=False) as z:
        for k in z.files:
            arm,name=k.split("__")
            pos=z[k][:,[0,2,3]]
            matches={}
            assert len(pos)==rec["arms"][arm]["evaluations"][name]
            for label,refs in (("original_ground",base),("diagnostic_apparent",transformed)):
                counts={}
                for radius in (120,200,240):
                    detections,d=associate(pos,refs,radius)
                    counts[str(radius)]=dict(matched=len(detections),median_distance_m=float(np.median(d)) if d else None,
                        extra_identity_unconfirmed=len(pos)-len(detections))
                matches[label]=counts
            tables[k]=dict(total=len(pos),references=matches)
    write(HERE/"results.json",dict(exposure_km2=rec["effective_common_footprint_km2"],
         known_histories=len(base),reference_contacts=sum(map(len,base.values())),one_pass_only=True,
         whole_sea_precision=None,whole_sea_true_false_alarm=None,methods=tables,
         selected_confirmation_unchanged=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=("blind","score"))
    (run if p.parse_args().stage=="blind" else assess)()
