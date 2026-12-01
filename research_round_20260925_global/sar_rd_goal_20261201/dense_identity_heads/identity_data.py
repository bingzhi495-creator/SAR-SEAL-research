"""Construct two-date object centres and sparse identities on the previously admitted normalized dual-pol grids."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse
import os
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT", HERE.parent))
POLAR=HERE.parent/"dense_polar_channels"
sys.path.insert(0,str(HERE.parent/"dense_ssl_probe"))
from inputs import schedule
sys.path.insert(0,str(POLAR))
from train_scan import EARLY,LATER,SEEDS,adapt,get,put,retained,scan,split

ARMS=("true","shuffled","center")
WIN=128
PAD=8


def prepare(data):
    scan.geolibs()
    cache=data/HERE.name
    cache.mkdir(exist_ok=True,parents=True)
    report={}
    for day in EARLY:
        src=data/"dense_polar_channels"/day
        with np.load(src.parent/f"{day}_patches.npz") as f:
            legacy_mask,legacy_ship=f["mask"],f["target"]
        _,entries,_,_=adapt.read_truth(day,data)
        by_tile=defaultdict(list)
        for kind,_,r,c in entries:
            by_tile[adapt.tile_name(r,c)].append((kind,r,c))
        roles=Counter()
        drop=Counter()
        same=Counter()
        heatmaps=[]
        identities=[]
        index=0
        for name in get(src/"grid.json")["files"]:
            with np.load(src/name) as grid:
                ro,co=grid["offset"]
                sr,sc,h,w=grid["core"]
                r,c=ro+sr,co+sc
                if split(day,r,c)!="train":
                    continue
                rr,cc=np.ogrid[r:r+h,c:c+w]
                valid=grid["domain"][sr:sr+h,sc:sc+w]&adapt.inside(rr,cc)
            sources=defaultdict(Counter)
            unknown=np.zeros_like(valid)
            ships=np.zeros_like(valid)
            for kind,tr,tc in by_tile[name]:
                ar,ac=tr-r,tc-c
                if kind=="ship":
                    ships[ar,ac]=True
                if kind=="uncertain":
                    unknown[ar,ac]=True
                elif kind in ("ship","nonship") and valid[ar,ac]:
                    sources[ar,ac][kind]+=1
                    roles[kind]+=1
            known=valid & ((adapt.around(unknown)>10)|ships)
            objs=np.zeros_like(valid)
            labels=np.full((h,w),-1,np.int8)
            for (ar,ac),ks in sources.items():
                if not known[ar,ac]:
                    drop.update(ks)
                    continue
                objs[ar,ac]=True
                if len(ks)>1:
                    same["conflicting_class_cells"]+=1
                else:
                    k=next(iter(ks))
                    same["redundant_same_class_rows"]+=ks[k]-1
                    labels[ar,ac]=int(k=="ship")
            heat=np.exp(-adapt.around(objs)**2/(2*1.5**2)).astype("f4")
            for i in range(0,h,WIN):
                for j in range(0,w,WIN):
                    m=known[i:i+WIN,j:j+WIN]
                    if not m.any():continue
                    pad=((0,WIN-m.shape[0]),(0,WIN-m.shape[1]))
                    assert np.array_equal(np.pad(m,pad),legacy_mask[index])
                    assert np.array_equal(legacy_ship[index,:m.shape[0],:m.shape[1]]==1,ships[i:i+WIN,j:j+WIN])
                    heatmaps.append(np.pad(heat[i:i+WIN,j:j+WIN],pad))
                    identities.append(np.pad(labels[i:i+WIN,j:j+WIN],pad,constant_values=-1))
                    index+=1
        targets=np.stack(heatmaps)
        ids=np.stack(identities)
        assert index==len(legacy_mask)
        assert not ((ids>=0)&~legacy_mask).any()
        assert not ((ids>=0)&(targets!=1)).any()
        assert int((ids==1).sum())==int(((legacy_ship==1)&legacy_mask).sum())
        np.savez_compressed(cache/f"{day}_targets.npz",heat=targets,identity=ids)
        report[day]=dict(windows=index,eligible_reference_rows=roles,masked_by_uncertain_reference=drop,
          coquantized=same,object_centers=int((targets==1).sum()),identity_ship=int((ids==1).sum()),
          identity_nonship=int((ids==0).sum()),all_original_masks_and_ship_centres_verified=True)
    put(HERE/"admission.json",report)


def shuffle_labels(ids,selected,n_first,seed):
    """Permute labels across fixed instances while preserving date and exact training exposure."""
    freq=np.bincount(selected.ravel(),minlength=len(ids))
    output=ids.copy()
    pos=np.argwhere(ids>=0)
    strata=defaultdict(list)
    for window,r,c in pos:
        strata[(int(window>=n_first),int(freq[window]))].append((window,r,c))
    rng=np.random.default_rng(np.random.SeedSequence([seed,14861]))
    stats=Counter()
    per_date=defaultdict(Counter)
    for (d,f),rows in sorted(strata.items()):
        w,r,c=np.asarray(rows).T
        old=ids[w,r,c]
        new=rng.permutation(old)
        output[w,r,c]=new
        assert np.array_equal(np.sort(old),np.sort(new))
        nflip=int((old!=new).sum())
        report=per_date[EARLY[d]]
        report["strata"]+=1
        report["two_class_strata"]+=int(len(np.unique(old))==2)
        report["changed_identity_centers"]+=nflip
        report["changed_exposure"]+=nflip*f
        report["all_centers"]+=len(rows)
        report["presented_distinct_centers"]+=len(rows)*int(f>0)
        report["presented_ship"]+=int((old==1).sum())*f
        report["presented_nonship"]+=int((old==0).sum())*f
        report["presented_changed_distinct_centers"]+=nflip*int(f>0)
        stats.update({"changed_exposures":nflip*f,"all_exposures":len(rows)*f})
    assert np.array_equal(ids>=0,output>=0) and stats["changed_exposures"]>0
    return output,dict(by_date=dict(per_date),whole=dict(stats))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    prepare(p.parse_args().data)
