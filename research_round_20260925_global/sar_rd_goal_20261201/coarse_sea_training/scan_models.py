"""Lock anonymous whole-water rankings before any vessel reference is loaded."""
from collections import defaultdict
import hashlib

import numpy as np
import torch
from scipy import ndimage

from train import CACHE, DATA, HERE, MODES, get_network, prior, read, store


def main():
    torch.set_num_threads(2)
    nets={m:[get_network(m,s) for s in prior.SEEDS] for m in MODES}
    thresholds={m:d["threshold"] for m,d in read(HERE/"source.json")["modes"].items()}
    source=HERE.parent/"norway_rd_search"
    prev=read(source/"blind.json")
    caps=[int(prev["union_km2"]//100),int(prev["union_km2"]//20)]
    assert caps==[6,32]
    peaks=defaultdict(list);grid_count=0
    for group in (30,33):
        for pi,part in enumerate(prev["groups"][str(group)]["parts"]):
            file=DATA/"norway_rd_search/private"/str(group)/("sea_"+part["part"]+".npz")
            with np.load(file,allow_pickle=False) as d:
                mask,core=d["mask"],d["core"]
                xy=np.full((*mask.shape,2),np.nan);xy[mask]=d["xy"]
                r,c=np.nonzero(core)
                assert len(r)==part["searched_cells"]
                grid_count+=len(r)
                for chan,key in (("rd","power"),("focused","reference")):
                    windows=np.lib.stride_tricks.sliding_window_view(d[key],(3,3))
                    fields={m:np.full(core.shape,-np.inf) for m in MODES}
                    for k in range(0,len(r),16384):
                        y,x=r[k:k+16384],c[k:k+16384]
                        batch=prior.relative(windows[y-1,x-1])
                        for m in MODES:
                            fields[m][y,x]=np.mean([prior.scores(net,batch) for net in nets[m]],axis=0)
                    for m,scores in fields.items():
                        arm=m+"_"+chan
                        selected=core & (scores==ndimage.maximum_filter(scores,size=3,mode="constant",cval=-np.inf))
                        for y,x in zip(*np.nonzero(selected)):
                            peaks[arm].append((arm,float(scores[y,x]),group,pi,int(y),int(x),*xy[y,x]))
    assert grid_count==46522
    arrays={};counts={}
    for arm,rows in peaks.items():
        ordered=prior.suppress(rows)
        name=arm.rsplit("_",1)[0]
        groups={"low":ordered[:caps[0]],"medium":ordered[:caps[1]],"source":[p for p in ordered if p[1]>=thresholds[name]]}
        counts[arm]=dict(before_nms=len(rows),after_nms=len(ordered),threshold=thresholds[name],emitted={})
        for setting,accepted in groups.items():
            key=arm+"__"+setting
            arrays[key]=np.asarray([(p[2],p[1],*p[-2:]) for p in accepted],dtype=float).reshape(-1,4)
            counts[arm]["emitted"][setting]=len(accepted)
    # Compare the entire old centered-model low/medium alarm lists, including scores and positions.
    with np.load(DATA/"norway_focused_cnn/blind.npz",allow_pickle=False) as obs:
        saved=obs["rows"]
        for chan,ai in (("rd",0),("focused",2)):
            for setting,si in (("low",0),("medium",1)):
                previous=saved[(saved[:,0]==ai)&(saved[:,1]==si),2:]
                assert np.array_equal(previous,arrays["centered_"+chan+"__"+setting])
    out=CACHE/"blind.npz"
    np.savez_compressed(out,**arrays)
    store("blind.json",dict(area_km2=prev["union_km2"],core_grid_count=grid_count,group_numbers=[30,33],caps=caps,
         original_low_medium_scores_and_positions_match_exactly=True,source_only_thresholds=thresholds,
         no_target_references_in_scan=True,arms=counts,private_output_sha256=hashlib.sha256(out.read_bytes()).hexdigest()))


if __name__=="__main__":
    main()
