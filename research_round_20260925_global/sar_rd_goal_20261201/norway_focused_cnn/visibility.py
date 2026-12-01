"""Compare local signal at sparse verified historical reports with equally observable anonymous sea controls."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

from extended_reference import fetch
from null_coverage import draws_for_track
from scan import HERE, GROUPS, read, write, weights


def grids(project,data):
    sys.path.insert(0,str(project/"denmark_rd_blind_search"))
    from search import ring_sum, score_grid
    model,nets,_=weights(project)
    root=data/"norway_rd_search/private"
    output={}
    for g in GROUPS:
        slices=read(HERE.parent/"norway_rd_search"/f"grid_{g}.json")["parts"]
        xy=[]
        sets=defaultdict(list)
        for ix,part in enumerate(sorted(slices,key=lambda p:p["suffix"])):
            with np.load(root/str(g)/("sea_"+part["suffix"]+".npz")) as z:
                valid,core=z["mask"],z["core"]
                if not core.any():continue
                rd,focus=z["power"],z["reference"]
                xy.append(z["xy"][core[valid]])
                count=ring_sum(valid.astype("i4"))
                shuffled=rd.copy()
                shuffled[valid]=np.random.default_rng(20240403+g+ix).permutation(rd[valid])
                for k,f in (("rd_contrast",rd),("focused_contrast",focus),("shuffled_rd_contrast",shuffled)):
                    sets[k].append(score_grid(f,valid,core,count)[core])
                for k,f in (("rd_cnn",rd),("focused_cnn",focus)):
                    sets[k].append(model.score_tile(f,core,nets)["true"][core])
        tree=cKDTree(np.concatenate(xy))
        output[g]=(tree,{k:np.concatenate(v) for k,v in sets.items()})
        assert all(len(v)==tree.n and np.isfinite(v).all() for v in output[g][1].values())
    return output


def run(project,data):
    torch.set_num_threads(2)
    refs,domains,_=fetch(project,data)
    fields=grids(project,data)
    rng=np.random.default_rng(20261203)
    draws=4000
    records=defaultdict(list)
    missing=defaultdict(list)
    for key in sorted(refs):
        locations=refs[key]
        controls=draws_for_track(locations,domains,rng,draws)
        for radius in (120,240):
            selected=defaultdict(list)
            for g,actual in locations.items():
                tree,scores=fields[g]
                points=np.vstack((actual, controls[g]))
                neighborhoods=tree.query_ball_point(points,radius)
                # Every point should have a nearby measured center; one just outside
                # a jagged cell edge may instead be unobservable and is excluded.
                for label,field in scores.items():
                    selected[label].append(np.array([field[ix].max() if len(ix) else -np.inf for ix in neighborhoods]))
            for label,vals in selected.items():
                peak=np.maximum.reduce(vals)
                eligible=peak[1:][np.isfinite(peak[1:])]
                assert np.isfinite(peak[0]) and len(eligible)>0
                q=(np.count_nonzero(eligible<peak[0])+.5*np.count_nonzero(eligible==peak[0]))/len(eligible)
                records[label,radius].append(float(q))
                missing[label,radius].append(draws-len(eligible))
    stats={}
    for (label,radius),items in records.items():
        a=np.asarray(items)
        stats.setdefault(label,{})[str(radius)]=dict(evaluable=len(a),
                 min_median_max=np.quantile(a,[0,.5,1]).tolist(),
                 above_95=int(np.count_nonzero(a>=.95)), above_99=int(np.count_nonzero(a>=.99)),
                 total_unobservable_control_positions=sum(missing[label,radius]))
    write(HERE/"signal_visibility.json",dict(draws_per_reference=draws,seed=20261203,
         distinct_references=len(refs),projected_grid_spacing_m=120,
         attribute="per-record fraction of equal-observability uniform sea controls with a lower local maximum",
         models_refit=False,by_signal_and_radius_m=stats))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path);p.add_argument("data",type=Path)
    a=p.parse_args();run(a.project,a.data)
