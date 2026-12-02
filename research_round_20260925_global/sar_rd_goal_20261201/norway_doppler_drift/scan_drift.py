"""Freeze the Norwegian phase-correction search results before using historical broadcasts."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from shapely import from_wkb
from shapely.ops import unary_union

from drift import HERE,MODES,PRIOR,old,read

sys.path.insert(0,str(HERE.parent/"finnish_independent_sea"))
from blind import neural_peaks,frozen_models,apply_rules


def run(project,data):
    from search import ring_sum,score_grid
    prior,nets,old_thresholds=frozen_models(project,data)
    nets={"sea_background":nets["sea_background"]}
    root=data/"norway_rd_search/private"
    cache=data/HERE.name
    peaks=defaultdict(list);domains={}
    thresholds={}
    for g in (30,33):
        stats=read(HERE/f"water_{g}.json")
        assert not stats["positions_used"]
        domains[g]=from_wkb((root/f"domain_{g}.wkb").read_bytes())
        for i,suffix in enumerate(sorted(stats["parts"])):
            with np.load(root/str(g)/f"sea_{suffix}.npz",allow_pickle=False) as z:
                valid=z["mask"];core=z["core"]
                assert core.sum()==stats["parts"][suffix]["core_cells"]
                if not core.any():continue
                xy=np.full(valid.shape+(2,),np.nan);xy[valid]=z["xy"]
            count=ring_sum(valid.astype("i4"))
            with np.load(cache/f"water_{g}_{suffix}.npz",allow_pickle=False) as arrays:
                for mode in MODES:
                    v=arrays[mode]
                    score=score_grid(v,valid,core,count)
                    f=core & (score>0) & (score==ndimage.maximum_filter(score,size=3,mode="constant",cval=-np.inf))
                    key="classical_"+mode
                    peaks[key].extend((key,float(score[r,c]),g,i,int(r),int(c),*xy[r,c]) for r,c in zip(*np.nonzero(f)))
                    thresholds[key]={"z4":4.}
                    for k,rows in neural_peaks(v,core,xy,nets,prior,i,g,mode):
                        peaks[k].extend(rows)
                        thresholds[k]=old_thresholds["sea_background_rd"]
    km=unary_union(list(domains.values())).area/1e6
    assert abs(km-641.604291096447)<1e-7
    rules,positions=apply_rules(km,peaks,thresholds)
    previous=read(HERE.parent/"norway_aperture_compare/blind.json")
    legacy=PRIOR/"blind.npz"
    assert sha256(legacy.read_bytes()).hexdigest()==previous["candidate_sha256"]
    paired={"classical_unmodified":"contrast_common128","sea_background_unmodified":"source_cnn_common128"}
    with np.load(legacy,allow_pickle=False) as old_arrays:
        for ours,theirs in paired.items():
            for point in ("low","medium","threshold"):
                newpoint=point if point!="threshold" else ("z4" if ours.startswith("classical") else "source")
                assert np.array_equal(positions[ours+"__"+newpoint],old_arrays[theirs+"__"+point])
    out=cache/"blind.npz"
    temporary=out.with_suffix(".partial.npz")
    np.savez_compressed(temporary,**positions);temporary.replace(out)
    old.write(HERE/"blind.json",dict(area_km2=km,counts=rules,positions_used=False,
        file_sha256=sha256(out.read_bytes()).hexdigest(),all_six_unmodified_alert_lists_identical=True))


def assess(project,data):
    sys.path.insert(0,str(HERE.parent/"norway_focused_cnn"))
    from extended_reference import fetch
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from associate import associate
    m=read(HERE/"blind.json")
    path=data/HERE.name/"blind.npz"
    assert sha256(path.read_bytes()).hexdigest()==m["file_sha256"] and not m["positions_used"]
    ref,_,_=fetch(project,data)
    report={}
    with np.load(path,allow_pickle=False) as stored:
        for key in stored.files:
            p=stored[key][:,[0,2,3]]
            a,setting=key.split("__")
            assert m["counts"][a]["detected"][setting]==len(p)
            hits={}
            for r in (120,200,240):
                ids,_=associate(p,ref,r)
                hits[str(r)]=len(ids)
            report[key]=dict(alarms=len(p),hits=hits)
    old.write(HERE/"results.json",dict(unique_eligible=len(ref),same_pass_development=True,
        area_km2=m["area_km2"],whole_sea_precision=None,whole_sea_false_alarm_rate=None,outputs=report))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    p.add_argument("stage",choices=("blind","assess"));a=p.parse_args()
    (run if a.stage=="blind" else assess)(a.project,a.data)
