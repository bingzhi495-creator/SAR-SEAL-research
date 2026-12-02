"""Scan the two July calibration areas or the two previously used development scenes."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from fit_axis import HERE,ARMS,SEEDS,EARLY,adapt,get,put,model
from train_scan import LATER,split,peak_indices,suppress


def compress(rows):
    result={}
    for key,chunks in rows.items():
        points=[("sea",float(s),0,0,int(r),int(c),c*20.,r*20.)
                for s,r,c in np.concatenate(chunks)]
        result[key]=np.asarray([(p[1],p[4],p[5]) for p in suppress(points)],dtype="f8").reshape(-1,3)
    return result

def scan_day(data,day):
    adapt.gpu_setup()
    cache=data/HERE.name
    src=data/"dense_polar_channels"/day
    models=defaultdict(list)
    for name in ARMS:
        for seed in SEEDS:
            _,net=model(data,seed,torch)
            net.load_state_dict(torch.load(cache/f"{name}_{seed}.pt",map_location="cpu"))
            models[name].append(net.cuda().eval())
    early=day in EARLY
    geo=None if early else np.load(data/"multidate_dense_control"/f"{day}_domain.npz")
    full=defaultdict(list);external=defaultdict(list)
    cells=0;subcells=0
    for name in get(src/"grid.json")["files"]:
        with np.load(src/name) as z, torch.inference_mode():
            r0,c0=z["offset"]
            sr,sc,h,w=z["core"]; row,col=r0+sr,c0+sc
            if early and split(day,row,col)!="cal":
                continue
            domain=z["domain"]
            core=np.s_[sr:sr+h,sc:sc+w]
            valid=np.zeros_like(domain)
            rows,cols=np.ogrid[row:row+h,col:col+w]
            valid[core]=domain[core] & (adapt.inside(rows,cols) if early else True)
            cells+=int(valid.sum())
            if geo is not None:
                sub=np.zeros_like(domain)
                sub[core]=geo[name[:-4]]
                assert not (sub&~valid).any()
                subcells+=int(sub.sum())
            x=torch.from_numpy(np.stack((z["vh"],z["vv"]))[None]).cuda()
            for arm in ARMS:
                fields=[m(x) for m in models[arm]]
                scores=torch.stack(fields).mean(0)[0,0].cpu().numpy()
                a,b=peak_indices(scores,domain)
                admitted=valid[a,b]
                a,b=a[admitted],b[admitted]
                peaks=np.column_stack((scores[a,b],a+r0,b+c0))
                full[arm].append(peaks)
                if geo is not None:
                    external[arm].append(peaks[sub[a,b]])
    compressed=compress(full)
    with np.load(src.parent/f"{day}_calls.npz") as prior:
        assert np.array_equal(compressed["ordinary"],prior["aligned"])
    np.savez_compressed(cache/f"{day}_calls.npz",**compressed)
    old=get(HERE.parent/"dense_identity_heads"/f"scan_{day}.json")
    assert cells==old["cells"] and (early or subcells==old["isolated_cells"])
    if geo is not None:
        geo.close()
        subs=compress(external)
        with np.load(data/"dense_identity_heads"/f"{day}_sub_calls.npz") as prior:
            assert np.array_equal(subs["ordinary"],prior["ordinary"])
        np.savez_compressed(cache/f"{day}_sub_calls.npz",**subs)
    put(HERE/f"scan_{day}.json",dict(cells=cells,area_km2=cells*.0004,isolated_cells=None if early else subcells,
        isolated_area_km2=None if early else subcells*.0004,ordinary_full_and_applicable_isolated_complete_candidates_exact=True,
        calls={k:len(v) for k,v in compressed.items()},isolated_calls=None if early else {k:len(v) for k,v in subs.items()}))
    print(day,cells,subcells,flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("early","late"))
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    if args.part=="late":
        assert (HERE/"thresholds.json").is_file()
    for date in EARLY if args.part=="early" else LATER:
        scan_day(args.data,date)

