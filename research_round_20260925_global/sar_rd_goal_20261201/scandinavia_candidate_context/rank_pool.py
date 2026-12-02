"""Freeze four scores on the same precomputed-style, post-suppression CNN proposal set."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
import torch

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
DATA = Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
WORK = DATA / HERE.name
NAMES = ("cnn","local_db","local_z","classical_z")
DAYS = ("20240403","20241026")


def read(p):
    return json.loads(p.read_bytes())


def write(p,v):
    p.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf8")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def domain(day):
    if day==DAYS[0]:
        return read(PROJECT/"denmark_rd_blind_search/blind_search.json"), PROJECT/"denmark_iw3_repeat/private"
    return read(PROJECT/"october_independent_pass/domain.json"), DATA/"october_independent_pass/private"


def check_archive(day,arr,caps):
    if day==DAYS[0]:
        root=PROJECT/"source_sea_background"
        m=read(root/"blind.json")
        path=root/"private/blind.npy"
        assert digest(path)==m["local_positions_sha256"]
        a=np.load(path)
        assert len(arr)==m["counts"]["sea_background_rd"]["after_nms"]
        for k,n in enumerate([caps["low"],caps["medium"],caps["source_count"]]):
            assert np.array_equal(a[(a[:,0]==1)&(a[:,1]==k),2:],arr[:n,[1,5,6]])
    else:
        root=DATA/"october_model_transfer"
        m=read(root/"manifest.json")
        path = root/"private/blind_positions.npz"
        assert digest(path)==m["positions_digest"]
        with np.load(path) as a:
            for k,n in (("low",caps["low"]),("threshold",caps["source_count"])):
                assert np.array_equal(a["cnn_sea_background_rd_"+k],arr[:n,[1,5,6,0]])


def run(day,relative,scores,nets,ring_sum,score_grid,suppress,threshold):
    meta,cache=domain(day)
    rows, detail=[], []
    numeric_err=0.
    for g,group in zip(meta["groups"],meta["parts"]):
        assert group["group"]==g
        for pi,part in enumerate(group["parts"]):
            suffix=f"{g}_12_{part['part']}" if day==DAYS[0] else part["suffix"]
            with np.load(cache/str(g)/f"sea_{suffix}.npz") as z:
                mask,rd,fo=z["mask"],z["power"],z["reference"]
                xy=np.full((*mask.shape,2),np.nan)
                xy[mask]=z["xy"]
            valid=mask & np.isfinite(rd)&(rd>0)&np.isfinite(fo)&(fo>0)
            count=ring_sum(valid.astype(np.int32))
            core=ndimage.binary_erosion(valid,structure=np.ones((3,3)))&(count>=100)
            assert int(core.sum())==part["searched_cells"]
            if not core.any():
                continue
            windows=np.lib.stride_tricks.sliding_window_view(rd,(3,3))
            rr,cc=np.nonzero(core)
            cnn=np.full(core.shape,-np.inf)
            for j in range(0,len(rr),16384):
                r,c=rr[j:j+16384],cc[j:j+16384]
                x=relative(windows[r-1,c-1])
                cnn[r,c]=np.mean([scores(net,x) for net in nets],axis=0)
            peaks=core & (cnn==ndimage.maximum_filter(cnn,size=3,mode="constant",cval=-np.inf))
            r,c=np.nonzero(peaks)
            zscore=score_grid(rd,valid,core,count)
            db=10*np.log10(rd[valid])
            centered=np.zeros(rd.shape)
            centered[valid]=db-np.median(db)
            mean=ring_sum(centered)/np.maximum(count,1)
            sigma=np.sqrt(np.maximum(ring_sum(centered**2)/np.maximum(count,1)-mean**2,0))
            assert np.all(sigma[r,c]>1e-6)
            local_db=10*np.log10(windows[r-1,c-1].astype(float))
            delta=local_db[:,1,1]-np.median(local_db,axis=(1,2))
            values=np.c_[delta,delta/sigma[r,c],zscore[r,c]]
            # Compare to direct masked samples for evenly spaced local peaks.
            for i in np.linspace(0,len(r)-1,min(len(r),16),dtype=int):
                y,x=r[i],c[i]
                y0,y1=max(0,y-6),min(rd.shape[0],y+7)
                x0,x1=max(0,x-6),min(rd.shape[1],x+7)
                ok=valid[y0:y1,x0:x1].copy()
                ok[y-2-y0:y+3-y0,x-2-x0:x+3-x0]=False
                ring=10*np.log10(rd[y0:y1,x0:x1][ok].astype(float))
                expected=[delta[i]/ring.std(),(local_db[i,1,1]-ring.mean())/ring.std()]
                numeric_err=max(numeric_err,float(np.max(np.abs(values[i,1:]-expected))))
            # Keep CNN originals in their native tie order; look up side scores by integer key.
            for k,(y,x) in enumerate(zip(r,c)):
                rows.append(("cnn",float(cnn[y,x]),g,pi,int(y),int(x),*xy[y,x]))
                detail.append(values[k])
    extra={v[2:6]: e for v,e in zip(rows,detail)}
    accepted=suppress(rows)
    arr=np.array([v[1:] for v in accepted],float)
    all_scores=np.c_[arr[:,0],np.array([extra[v[2:6]] for v in accepted])]
    assert np.isfinite(all_scores).all() and numeric_err<2e-4
    area=meta["combined_exposure_km2"]
    caps=dict(low=int(area//100),medium=int(area//20),source_count=int(np.sum(arr[:,0]>=threshold)))
    check_archive(day,arr,caps)
    output=WORK/f"pool_{day}.npz"
    np.savez_compressed(output,locations=arr[:,[1,5,6]],scores=all_scores)
    return dict(groups=len(meta["groups"]),cells=meta["summed_searched_native_cells"],area_km2=area,
                source_polarization="VH",rd_polarization="VH" if day==DAYS[0] else "VV",
                local_peaks=len(rows),retained_proposals=len(arr),caps=caps,near_zero_ring_sd_proposals=0,
                max_direct_ring_error=numeric_err,committed_original_lists_exact=True,pool_hash=digest(output))


def main():
    WORK.mkdir(exist_ok=True)
    sys.path.insert(0,str(PROJECT/"october_model_transfer"))
    from evaluate_blind import bind,checkpoints
    network,relative,scores,_,ring_sum,suppress,_=bind(PROJECT)
    from search import score_grid
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    models,registry=checkpoints(PROJECT,network)
    assert json.dumps(registry,sort_keys=True)==json.dumps(read(PROJECT/"october_model_transfer/registration.json"),sort_keys=True)
    threshold=registry["thresholds"]["sea_background"]
    runs={day:run(day,relative,scores,models["sea_background"],ring_sum,score_grid,suppress,threshold) for day in DAYS}
    write(HERE/"blind.json",dict(uses_reference=False,source_cnn_cutoff=threshold,score_columns=NAMES,dates=runs))


if __name__=="__main__":
    main()

