"""Full-aperture native power and normalized local cross-spectrum between adjacent Doppler bins."""
from collections import Counter,defaultdict
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import numpy as np
from scipy.fft import fft,fftshift

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT",HERE.parent))
PRIOR=HERE.parent/"native_rd_crop_classification"
sys.path[:0]=[str(PRIOR),str(ROOT)]
import prepare as original


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def transform(x):
    return fftshift(fft(x,axis=0,norm="ortho"),axes=0)


def analyze(f):
    n=len(f)
    freq=fftshift(np.fft.fftfreq(n))
    bins=np.floor((freq+.5)*64).astype(int).clip(0,63)
    counts=np.bincount(bins)
    starts=np.r_[0,np.flatnonzero(np.diff(bins))+1]
    assert len(starts)==64 and (counts>0).all()
    def pooled(v):
        return np.add.reduceat(v,starts,axis=0).reshape(64,64,8).sum(2)
    successor=np.roll(f,-1,axis=0)
    p=np.abs(f)**2
    a=pooled(p);b=pooled(np.roll(p,-1,axis=0))
    numerator=pooled(successor*np.conj(f));denom=np.sqrt(a*b)
    c=np.divide(numerator,denom,out=np.zeros_like(numerator),where=denom>0)
    # Preserve the publisher-cohort baseline rounding/grouping order exactly.
    v=(np.add.reduceat(p,starts,axis=0)/counts[:,None]).reshape(64,64,8).mean(axis=2)
    db=(np.clip(10*np.log10(np.maximum(v/v.mean(),1e-12)),-24,24)/24).astype("f4")
    assert np.max(abs(c))<=1+1e-12
    return db,c,starts,counts


def check(x,f,c,start,counts):
    center=27;rbin=17
    ranks=np.arange(start[center],start[center]+counts[center]+1)
    cols=np.arange(8*rbin,8*(rbin+1))
    n=len(x);freq=fftshift(np.fft.fftfreq(n))
    direct=np.exp(-2j*np.pi*freq[ranks,None]*np.arange(n)[None,:])@x[:,cols]/np.sqrt(n)
    lo,hi=direct[:-1],direct[1:]
    val=np.vdot(lo,hi)/np.sqrt(np.vdot(lo,lo).real*np.vdot(hi,hi).real)
    err=dict(explicit_frequency_coefficients=float(np.max(abs(direct-f[np.ix_(ranks,cols)]))/np.max(abs(direct))),
             independent_pooled_cross_abs=float(abs(val-c[center,rbin])))
    constant=.73
    _,rot,_,_=analyze(transform(x*np.exp(1j*constant)))
    err["constant_phase_cross_abs"]=float(np.max(abs(c-rot)))
    for shift in (16,48):
        _,rot,_,_=analyze(transform(np.roll(x,shift,axis=0)))
        err[f"pulse_roll_{shift}_cross_abs"]=float(np.max(abs(rot-c*np.exp(-2j*np.pi*shift/n))))
    assert max(err.values())<2e-11,err
    return err


def main(data):
    cache=data/HERE.name;cache.mkdir(exist_ok=True,parents=True)
    with np.load(data/PRIOR.name/"derived/cohort.npz",allow_pickle=False) as z:
        ids=z["key"].tolist();days=z["day"];swaths=z["swath"];baseline=z["x"]
    assert len(set(ids))==len(ids)==531
    index={k:i for i,k in enumerate(ids)}
    # Choose the lowest identifier in every existing date-by-subswath cell before reading outcomes.
    checks={}
    for i,(d,w) in enumerate(zip(days,swaths)):
        old=checks.get((d,w))
        if old is None or int(ids[i])<int(old):
            checks[d,w]=ids[i]
    wanted=set(checks.values())
    flds={name:np.zeros((len(ids),2,64,64),dtype="f4") for name in ("observed","random")}
    found=set();test=[];max_mag=0.;amplitude=defaultdict(list)
    def accept(k,arr):
        nonlocal max_mag
        assert k in index and k not in found
        found.add(k)
        x=np.asarray(arr,dtype="c16")
        assert arr.dtype==np.complex64 and arr.shape[1]==512 and np.isfinite(x).all() and np.any(x)
        f=transform(x);db,c,start,counts=analyze(f)
        i=index[k]
        assert np.array_equal(db,baseline[i])
        if k in wanted:test.append(check(x,f,c,start,counts))
        rng=np.random.default_rng([20261204,461,int(k)])
        shuffled=np.abs(f)*np.exp(2j*np.pi*rng.random(f.shape))
        mag=float(np.max(abs(np.abs(f)-np.abs(shuffled)))/np.max(abs(f)))
        max_mag=max(max_mag,mag)
        _,r,_,_=analyze(shuffled)
        for name,field in (("observed",c),("random",r)):
            flds[name][i]=np.stack((field.real,field.imag)).astype("f4")
            amplitude[name].append(float(np.median(abs(field))))
    sources=original.native_locations(ROOT,data)
    for k in ids:
        if k in sources:accept(k,np.load(sources[k],allow_pickle=False,mmap_mode="r"))
    loose=len(found);missing=set(ids)-found
    if missing:
        import zstandard
        from scan_publisher_nonship import Snapshot
        packed=Snapshot(ROOT/"intake_local/range_cache/train/range_compressed_rescaled")
        assert packed.limit==packed.total
        with zstandard.ZstdDecompressor().stream_reader(packed,closefd=False) as z,tarfile.open(fileobj=z,mode="r|") as stream:
            for member in stream:
                m=re.fullmatch(r"s1[ab]-iw-raw-s-vh-.*-VD_(\d+)_rescaled\.npy",Path(member.name).name)
                if m and m[1] in missing and member.isfile():
                    k=m[1]
                    accept(k,np.load(BytesIO(stream.extractfile(member).read()),allow_pickle=False))
                    missing.remove(k)
                    if not missing:break
    assert found==set(ids) and len(test)==len(wanted) and max_mag<1e-12
    np.savez_compressed(cache/"fields.npz",key=np.array(ids),**flds)
    save(HERE/"signal_checks.json",dict(crops=len(ids),loose_files=loose,archive_entries=len(ids)-loose,
            original_power_maps_exact=len(ids),test_crop_count=len(test),max_magnitude_relative_error=max_mag,
            max_physical_check_errors={field:max(v[field] for v in test) for field in test[0]},
            median_across_chips_of_median_cell_cross_magnitude={k:float(np.median(v)) for k,v in amplitude.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);main(p.parse_args().data)
