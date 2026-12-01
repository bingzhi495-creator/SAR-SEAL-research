"""Compare actual pre-focusing & focusing range structure without choosing a vessel peak."""
import argparse
from collections import Counter
from io import BytesIO
import os
from pathlib import Path
import re
import sys
import tarfile
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.fft import fft,fftshift
import tifffile
import zstandard
from axis import HERE,ROOT,DATA,OUT,save,spread
sys.path.insert(0,str(HERE.parent/"native_rd_crop_classification"))
import prepare
from focused_ceiling.extract import Parts
from scan_publisher_nonship import Snapshot


def build():
    z=np.load(DATA/"native_rd_crop_classification/derived/cohort.npz")
    ids=z["key"].tolist();index={k:i for i,k in enumerate(ids)}
    early=np.isin(z["day"],prepare.DAYS[:5])
    power=np.zeros((len(ids),8,512))
    total=np.zeros((len(ids),512))
    focus=np.full((len(ids),512),np.nan)
    found=set();maxerr=0.
    def take(key,raw):
        nonlocal maxerr
        assert key not in found and key in index and raw.shape[1]==512 and np.isfinite(raw).all()
        x=np.asarray(raw,dtype="c16")
        s=fftshift(fft(x,axis=0,norm="ortho"),axes=0);p=np.abs(s)**2
        b=np.floor((fftshift(np.fft.fftfreq(len(p)))+.5)*8).astype(int).clip(0,7)
        starts=np.r_[0,np.where(np.diff(b))[0]+1]
        assert len(starts)==8
        i=index[key];power[i]=np.add.reduceat(p,starts,axis=0)/np.bincount(b)[:,None]
        total[i]=p.mean(0);direct=(abs(x)**2).mean(0)
        err=float(np.linalg.norm(total[i]-direct)/np.linalg.norm(direct))
        maxerr=max(err,maxerr);found.add(key)
    loose=prepare.native_locations(ROOT,DATA)
    for k in sorted(set(ids)&set(loose)):
        take(k,np.load(loose[k],allow_pickle=False,mmap_mode="r"))
    nloose=len(found);missing=set(ids)-found
    if missing:
        snap=Snapshot(ROOT/"intake_local/range_cache/train/range_compressed_rescaled")
        assert snap.limit==snap.total
        with zstandard.ZstdDecompressor().stream_reader(snap,closefd=False) as zs,tarfile.open(fileobj=zs,mode="r|") as arc:
            for m in arc:
                s=re.fullmatch(r"s1[ab]-iw-raw-s-vh-.*-VD_(\d+)_rescaled\.npy",Path(m.name).name)
                if s and s[1] in missing and m.isfile():
                    take(s[1],np.load(BytesIO(arc.extractfile(m).read()),allow_pickle=False));missing.remove(s[1])
                    if not missing:break
    assert len(found)==531 and maxerr<1e-12
    keys={ids[i] for i in np.flatnonzero(early)}
    parts=sorted((ROOT/"slc_local/range_cache/train/patches").glob("*.bin"))
    assert sum(p.stat().st_size for p in parts)==3709705662
    src=Parts(parts);nfocus=0
    with zstandard.ZstdDecompressor().stream_reader(src,closefd=False) as zs,tarfile.open(fileobj=zs,mode="r|") as arc:
        for m in arc:
            s=re.fullmatch(r"DB_OPENSAR_VD_(\d+)_SLC_VH\.tiff",Path(m.name).name)
            if s and s[1] in keys:
                v=tifffile.imread(BytesIO(arc.extractfile(m).read()))
                assert v.shape==(512,512) and np.iscomplexobj(v)
                w=abs(v.astype("c16"))**2
                counts=(w>0).sum(0)
                focus[index[s[1]]]=np.divide(w.sum(0),counts,out=np.full(512,np.nan),where=counts>0)
                keys.remove(s[1]);nfocus+=1
                if not keys:break
    assert nfocus==298
    np.savez_compressed(OUT/"profiles.npz",key=np.array(ids),power=power,total=total,focus=focus)
    save("spectrum.json",dict(n=len(ids),bands=8,range_columns=512,loose_files=nloose,train_archive_members=len(ids)-nloose,
        maximum_relative_parseval_error=maxerr,early_original_complex_slc_files=nfocus))


def smooth(v,w,sigma):
    g=gaussian_filter1d(w.astype(float),sigma,mode="nearest")
    return np.divide(gaussian_filter1d(np.where(w,v,0.),sigma,mode="nearest"),g,out=np.zeros_like(g),where=g>1e-8)


def detrend(v,truth):
    grid=np.arange(512)
    good=(v>0)&np.isfinite(v)&(grid>=16)&(grid<496)&(abs(grid-truth)>32)
    if not np.any(good):
        return np.full(512,np.nan)
    base=np.log(np.maximum(v,np.median(v[good])*1e-12))
    return np.where(good,smooth(base,good,3.)-smooth(base,good,20.),np.nan)


def xcorr(a,b):
    out=[]
    for lag in range(-80,81):
        u=a[max(0,-lag):min(512,512-lag)];v=b[max(0,lag):min(512,512+lag)]
        sel=np.isfinite(u)&np.isfinite(v)
        if sel.sum()<100 or min(np.std(u[sel]),np.std(v[sel]))<1e-10:
            out.append(np.nan)
        else:out.append(np.corrcoef(u[sel],v[sel])[0,1])
    return np.asarray(out)


def compare():
    z=np.load(DATA/"native_rd_crop_classification/derived/cohort.npz")
    pp=np.load(OUT/"profiles.npz");ax=np.load(OUT/"axes.npz")
    assert np.array_equal(pp["key"],ax["key"]) and np.array_equal(z["key"],ax["key"])
    focus=pp["focus"];total=pp["total"];truth=ax["nominal"]
    results=[];swaths=[]
    for i in np.flatnonzero(np.isin(z["day"],prepare.DAYS[:5])):
        a=detrend(focus[i],truth[i]);b=detrend(total[i],truth[i])
        forward=xcorr(a,b);backward=xcorr(a,b[::-1])
        if not np.any(np.isfinite(forward)) or not np.any(np.isfinite(backward)):continue
        j=np.nanargmax(forward)
        results.append([j-80,forward[j],forward[80],np.nanmax(backward),np.nanmax(forward[72:89]),np.nanmax(backward[72:89])])
        swaths.append(z["swath"][i])
    arr=np.array(results);swaths=np.array(swaths)
    def stats(q):
        best,corr,zero,rev,near,near_rev=q.T
        reliable=corr>=.5
        return dict(n=len(q),best_lag_RDas_minus_SLCCenter_columns=spread(best),abs_best_lag=spread(abs(best)),
             peak_within_8=int((abs(best)<=8).sum()),peak_within_24=int((abs(best)<=24).sum()),
             max_forward_r=spread(corr),nominal_forward_r=spread(zero),forward_higher_than_reversed=int((corr>rev).sum()),
             near_forward_higher_than_near_reversed=int((near>near_rev).sum()),
             strong_forward_peak_n=int(reliable.sum()),strong_within_8=int((reliable&(abs(best)<=8)).sum()),
             strong_within_24=int((reliable&(abs(best)<=24)).sum()),
             strong_best_lag=spread(best[reliable]) if reliable.any() else None)
    save("registration.json",dict(early_n=298,measurable=len(arr),overall=stats(arr),by_swath={w:stats(arr[swaths==w]) for w in sorted(set(swaths))}))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=["build","compare"]);args=parser.parse_args()
    (build if args.action=="build" else compare)()
