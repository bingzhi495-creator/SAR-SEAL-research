"""Reproduce both autonomous proposal sources, then freeze one equal-count fusion."""
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"scandinavia_candidate_context"))
from rank_pool import DATA,PROJECT,WORK as PREVIOUS,DAYS,domain,read,write,digest
sys.path.insert(0,str(PROJECT/"denmark_rd_blind_search"))
from search import score_grid,ring_sum,suppress

WORK=DATA/HERE.name


def counted_mix(classic,cnn,n):
    both=(classic,cnn)
    cursors=[0,0]
    accepted=[]
    for k in range(n):
        branch=k%2
        while cursors[branch]<len(both[branch]):
            p=both[branch][cursors[branch]]
            cursors[branch]+=1
            if all(np.sum((q[1:]-p[1:])**2)>240**2 for q in accepted):
                accepted.append(p)
                break
        else:
            raise ValueError("Insufficient candidates for the registered cap")
    a=np.asarray(accepted)
    assert not cKDTree(a[:,1:]).query_pairs(240)
    return a,cursors


def old_checks(day,meta,kept,xy):
    if day==DAYS[0]:
        f=PROJECT/"denmark_rd_blind_search/private/new/blind_positions.npy"
        assert digest(f)==meta["private_file_commitments"][f.name]
        original=np.load(f)
        checks=0
        for idx,(kind,view) in enumerate((("z4",xy[kept[:,0]>=4]),("one_per_100",xy[:meta["low_medium_alarm_caps"][0]]),("one_per_20",xy[:meta["low_medium_alarm_caps"][1]]))):
            np.testing.assert_array_equal(view,original[(original[:,0]==0)&(original[:,1]==idx),2:])
            checks+=len(view)
        assert len(xy)==meta["counts"]["rd"]["after_nms"]
        return checks
    meta=read(PROJECT/"october_independent_pass/classical.json")
    f=DATA/"october_independent_pass/private/classical.npz"
    assert digest(f)==meta["positions_digest"]
    n=0
    with np.load(f) as source:
        for k in source.files:
            if not k.startswith("rd_"):
                continue
            rule=meta["methods"][k]
            a=xy[:rule["total_alarm_cap"]] if rule["threshold"] is None else xy[kept[:,0]>=rule["threshold"]]
            np.testing.assert_array_equal(a,source[k]);n+=len(a)
    return n


def run(day):
    meta,cache=domain(day)
    coords=[];peaks=[]
    for g,entry in zip(meta["groups"],meta["parts"]):
        for pi,part in enumerate(entry["parts"]):
            suffix=f"{g}_12_{part['part']}" if day==DAYS[0] else part["suffix"]
            with np.load(cache/str(g)/f"sea_{suffix}.npz") as z:
                m,rd,fo=z["mask"],z["power"],z["reference"]
                xy=np.full((*m.shape,2),np.nan);xy[m]=z["xy"]
            valid=m&np.isfinite(rd)&(rd>0)&np.isfinite(fo)&(fo>0)
            n=ring_sum(valid.astype(np.int32))
            core=ndimage.binary_erosion(valid,structure=np.ones((3,3)))&(n>=100)
            assert np.sum(core)==part["searched_cells"]
            coords.append(np.c_[np.full(core.sum(),g),xy[core]])
            field=score_grid(rd,valid,core,n)
            local=core & (field>0) & (field==ndimage.maximum_filter(field,size=3,mode="constant",cval=-np.inf))
            peaks.extend(("rd",float(field[r,c]),g,pi,int(r),int(c),*xy[r,c]) for r,c in zip(*np.nonzero(local)))
    raw=np.array([[p[2],*p[-2:]] for p in peaks])
    kept=np.array([p[1:] for p in suppress(peaks)],float)
    cls=kept[:,[1,5,6]]
    n_verified=old_checks(day,meta,kept,cls)
    parent=read(HERE.parent/"scandinavia_candidate_context/blind.json")["dates"][day]
    cnn_path=PREVIOUS/f"pool_{day}.npz"
    assert digest(cnn_path)==parent["pool_hash"]
    with np.load(cnn_path) as z:
        cnn=z["locations"]
    assert len(cnn)==parent["retained_proposals"]
    n=parent["caps"]["low"]
    assert n%2==0
    mixed,cursors=counted_mix(cls,cnn,n)
    after=np.unique(np.vstack([cls,cnn]),axis=0)
    before=np.unique(np.vstack([raw,cnn]),axis=0)
    core=np.vstack(coords)
    assert len(core)==meta["summed_searched_native_cells"]
    points=dict(core=core,classic_before=raw,classic_after=cls,cnn_after=cnn,union_after=after,
                union_before=before,classic_low=cls[:n],cnn_low=cnn[:n],mixed_low=mixed,
                classic_half=cls[:n//2],cnn_half=cnn[:n//2])
    f=WORK/f"blind_{day}.npz"
    np.savez_compressed(f,**points)
    overlap={}
    for size in (n//2,n):
        a,b=cls[:size],cnn[:size]
        common=len(set(map(tuple,a))&set(map(tuple,b)))
        # One-to-one same-burst geometric coincidence counts are evaluated in score_stage.
        overlap[str(size)]=dict(exact_common=common,unique_points=2*size-common)
    return dict(area_km2=parent["area_km2"],date=day,low=n,counts={k:len(v) for k,v in points.items()},
                candidate_intersections=overlap,checked_original_classic_rows=n_verified,
                cnn_originals_previously_verified_and_bound=True,distinct_candidates_inspected_by_branch=cursors,
                final_mix_alarms_by_branch=[n//2,n//2],blind_hash=digest(f))


if __name__=="__main__":
    WORK.mkdir(exist_ok=True)
    write(HERE/"blind.json",dict(used_broadcast=False,dates={d:run(d) for d in DAYS}))
