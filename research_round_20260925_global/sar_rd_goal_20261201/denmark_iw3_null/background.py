"""Sample the pinned blind sea lattice without opening broadcast records or object coordinates."""
import argparse
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
PRIVATE=OUT/"private"
OLD=(1,4)
NEW=tuple(range(7,35,3))
OPS=("centre","along_azimuth_corridor")
CHANS=("power","reference")
sys.path.insert(0,str(ROOT/"marine_observability"))
from assess_sea import grid,rank


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p,out):
    p.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


def source(i):
    base=ROOT/("marine_observability" if i in OLD else "denmark_iw3_repeat")
    local=base/"private"
    if i in NEW:
        local/=str(i)
    return base,local


def stats(pair):
    n=len(pair)
    if not n:
        return dict(n=0,high=[0,0,0],fraction=None,percentiles=None)
    hi=pair>=.95
    counts=[int(hi[:,0].sum()),int(hi[:,1].sum()),int(hi.all(1).sum())]
    return dict(n=n,high=counts,fraction=[v/n for v in counts],
        percentiles={k:(100*np.percentile(pair[:,idx],[10,50,90])).tolist() for idx,k in enumerate(("rd","focused"))})


def block_stats(pair,blocks):
    numbers=np.unique(blocks)
    if not len(numbers):
        return dict(populated_blocks=0,equal_block_mean_fraction=None)
    by=np.asarray([stats(pair[blocks==n])["fraction"] for n in numbers])
    return dict(populated_blocks=len(numbers),equal_block_mean_fraction=by.mean(0).tolist(),
        block_fraction_deciles=np.percentile(by,[10,50,90],axis=0).tolist(),
        block_sample_size_min_median_max=np.percentile(np.unique(blocks,return_counts=True)[1],[0,50,100]).tolist())


def correlation(a,b,seed):
    ok=np.isfinite(a)&np.isfinite(b)
    a,b=a[ok],b[ok]
    if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:
        return dict(paired_neighbours=len(a),rho=None,shuffled_rho=None)
    return dict(paired_neighbours=len(a),rho=float(spearmanr(a,b).statistic),
        shuffled_rho=float(spearmanr(a,np.random.default_rng(seed).permutation(b)).statistic))


def measure(i):
    base,folder=source(i)
    status=read(base/f"blind_{i}_120.json")
    if status["used_ais"] or status["group"]!=i or status["grid_spacing_m_approx"]!=120:
        raise ValueError("Expected the locked 120 m lattice before broadcast joins")
    expected=sum(p["eligible_ocean_grid_cells"] for p in status["parts"])
    seed=20261201+31*i
    take=min(2048,expected)
    out=dict(group=i,eligible_sea_lattice=expected,drawn_without_replacement=take,grid_seed=seed,operators={})
    data={}
    if expected:
        xy,vals=grid(i,12,base,folder)
        assert len(xy)==expected and np.isfinite(xy).all()
        selected=np.sort(np.random.default_rng(seed).choice(len(xy),size=take,replace=False))
        tree=cKDTree(xy)
        rings=tree.query_ball_point(xy[selected],2500)
        rings=[np.asarray(r,dtype=np.int64)[np.linalg.norm(xy[r]-xy[idx],axis=1)>=750]
               for idx,r in zip(selected,rings)]
        dist,ind=tree.query(xy[selected],k=min(16,len(xy)))
        good=(dist>=90)&(dist<=180)
        near=ind[np.arange(take),np.argmax(good,axis=1)]
        nearby=good.any(axis=1)
        # Keep only anonymized membership, sufficient for resampling within each segment.
        _,block=np.unique(np.floor(xy[selected]/5000).astype(np.int64),axis=0,return_inverse=True)
    for j,op in enumerate(OPS):
        ranks=[]
        ids=[]
        exclude=Counter()
        autocorr={}
        if expected:
            for k,(idx,window) in enumerate(zip(selected,rings)):
                pair=[]
                for c in CHANS:
                    field=vals[c,op]
                    bg=field[window]
                    valid=bg[np.isfinite(bg)]
                    if not np.isfinite(field[idx]):
                        exclude[c+"_missing_centre"]+=1
                    elif len(valid)<16:
                        exclude[c+"_insufficient_ring"]+=1
                    else:
                        pair.append(rank(field[idx],valid))
                if len(pair)==2:
                    ranks.append(pair)
                    ids.append(k)
            for c in CHANS:
                field=vals[c,op]
                autocorr[c]=correlation(field[selected[nearby]],field[near[nearby]],seed+100+j)
        pair=np.array(ranks,dtype=np.float64).reshape(-1,2)
        groups=block[np.asarray(ids,int)] if ids else np.empty(0,int)
        data[op]=pair
        data[op+"_block"]=groups
        out["operators"][op]=dict(coverage_excluded=take-len(pair),overlapping_channel_exclusion_counts=dict(exclude),
            sea=stats(pair),spatial_blocks=block_stats(pair,groups),near_neighbour=autocorr)
    PRIVATE.mkdir(exist_ok=True)
    np.savez_compressed(PRIVATE/f"ranks_{i}.npz",**data)
    save(OUT/f"background_{i}.json",out)


def ready(i):
    base,folder=source(i)
    file=base/f"blind_{i}_120.json"
    return file.is_file() and all((folder/f"sea_{r['suffix']}.npz").is_file() for r in read(file)["parts"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("groups",type=int,nargs="*")
    args=cli.parse_args()
    for idx in (args.groups or (*OLD,*NEW)):
        if idx not in (*OLD,*NEW):
            raise ValueError("Unexpected group")
        if ready(idx) and not (OUT/f"background_{idx}.json").exists():
            measure(idx)
            print(idx,flush=True)
