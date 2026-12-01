"""Read previously generated historic power windows only at frozen RD candidate centres."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from fit_source import features, HERE

DAYS = ("20200719", "20200724", "20200824", "20200910")


def power20(x):
    h,w=x.shape
    return 10 * np.log10(np.power(10., x.astype("f8") / 10).reshape(h//2,2,w//2,2).mean((1,3)))


def collect(data, project, day, size):
    if day not in DAYS:
        raise ValueError("Date outside registered historical subset")
    folder = data / "dense_polar_channels" / day
    if day in DAYS[:2]:
        sys.path.insert(0,str(project/"ossdd_dense_detector"))
        import scan
        stage = scan.geometry(day)[0]
        vh = np.load(stage/"raw/VH_dB.npy", mmap_mode="r")
        vv = np.load(stage/"raw/VV_dB.npy", mmap_mode="r")
    else:
        vh = np.load(data/"dense_later_replay"/day/"cells10.npy", mmap_mode="r")[:,:,1]
        vv = np.load(folder/"vv10.npy", mmap_mode="r")
    with np.load(data/"dual_source_control"/f"{day}_calls.npz") as z:
        baseline=z["position"]
    by_tile=defaultdict(list)
    for i, (_, row, col) in enumerate(baseline):
        r,c = int(row), int(col)
        assert r == row and c == col
        by_tile[(r//512*512,c//512*512)].append((i,r,c))
    all_features=np.zeros((len(baseline),14))
    supported=np.zeros(len(baseline),bool)
    for (top,left), rows in by_tile.items():
        with np.load(folder/f"{top}_{left}.npz") as tile:
            r0,c0=tile["offset"]
            domain=tile["domain"]
        ids,windows=[],[]
        for i,r,c in rows:
            half=size//2
            rs,cs=r-r0-half,c-c0-half
            if rs<0 or cs<0 or rs+size>domain.shape[0] or cs+size>domain.shape[1]:
                continue
            if not domain[rs:rs+size,cs:cs+size].all():
                continue
            cut=np.s_[2*(r-half):2*(r+half),2*(c-half):2*(c+half)]
            a,b=vh[cut],vv[cut]
            if day in DAYS[2:]:
                assert (b>0).all()
                b=b.astype("f8")-2048
            assert np.min(a)>-32768 and np.min(b)>-32768
            x=np.stack((power20(a),power20(b)))
            assert x.shape==(2,size,size) and np.isfinite(x).all()
            ids.append(i)
            windows.append(x)
        if ids:
            all_features[ids]=features(np.stack(windows))
            supported[ids]=True
    cache=data/HERE.name
    cache.mkdir(parents=True,exist_ok=True)
    tag="" if size==32 else "_8"
    np.savez(cache/f"{day}_features{tag}.npz", features=all_features, supported=supported)
    print(day,"eligible",int(supported.sum()),"of",len(baseline),flush=True)


def reweight(data,size,physical=False):
    cache = data/HERE.name
    tag="" if size==32 else "_8"
    with np.load(cache/f"weights{tag}.npz") as f:
        weights=dict(f)
    if physical:
        tag="_physical" if size==8 else "_physical32"
    coverage={}
    for day in DAYS:
        with np.load(cache/f"{day}_features{tag}.npz") as z:
            rows=z["features"]
            ok=z["supported"]
        with np.load(data/"dual_source_control"/f"{day}_calls.npz") as z:
            base=z["position"]
        assert len(base)==len(rows)
        arms={"base":base}
        for key in ("facility","noise"):
            w=weights[key]
            full=base.copy()
            raw=(rows[ok]-weights["mean"])/weights["scale"]@w[:-1]+w[-1]
            full[ok,0] += .25*np.clip(raw,-3.,3.)
            assert np.array_equal(full[~ok],base[~ok])
            assert np.array_equal(full[:,1:],base[:,1:])
            arms[key]=full[np.argsort(-full[:,0],kind="stable")]
        np.savez(cache/f"{day}_scores{tag}.npz", **arms)
        coverage[day]={"candidates":len(base),"complete_windows":int(ok.sum()),
                       "base_fallback":int((~ok).sum()),"fraction":float(ok.mean())}
    (HERE/f"coverage{tag}.json").write_text(json.dumps(coverage,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("task",choices=["windows","reweight"])
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    parser.add_argument("--size", type=int, choices=[8,32], default=32)
    parser.add_argument("--physical", action="store_true")
    args=parser.parse_args()
    if args.task=="windows":
        for day in DAYS:
            collect(args.data,args.project,day,args.size)
    else:
        reweight(args.data,args.size,args.physical)
