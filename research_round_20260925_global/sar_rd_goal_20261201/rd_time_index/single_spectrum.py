"""Produce one real, full-aperture RD power image at native and bandwidth-matched resolution."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft,fftshift

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"private"
LOCAL.mkdir(exist_ok=True)


def main(group,path):
    rc=np.load(path,mmap_mode="r")
    n,width=rc.shape
    assert (n,width)==(1410,17184)
    win=np.hanning(n).astype(np.float32)
    e=float(np.sum(win.astype(float)**2))
    full=np.lib.format.open_memmap(LOCAL/f"full_{group}.npy",mode="w+",dtype=np.float32,shape=rc.shape)
    pooled=np.zeros((64,width),np.float32)
    hz=np.fft.fftshift(np.fft.fftfreq(n))
    assignment=(np.floor(hz*64+32+.5).astype(int))%64
    err=0.
    for start in range(0,width,512):
        z=rc[:,start:start+512]*win[:,None]
        f=fftshift(fft(z,axis=0),axes=0)
        p=(f.real**2+f.imag**2)/e
        assert np.isfinite(p).all() and p.min()>=0
        sig=np.sum(abs(z)**2,dtype=np.float64)
        err=max(err,abs(p.sum(dtype=float)*e/n-sig)/sig)
        full[:,start:start+512]=p
        for i in range(64):
            pooled[i,start:start+512]=p[assignment==i].mean(axis=0)
    assert err<1e-6
    full.flush()
    np.save(LOCAL/f"pooled_{group}.npy",pooled)
    state=dict(group=group,actual_full_pulses=n,original_shape=list(full.shape),pooled_shape=list(pooled.shape),
               dtype="float32",phase_preserved=False,range_bins=width,max_parseval_relative_error=err,
               coarse_freq_members_min_max=[int(np.bincount(assignment).min()),int(np.bincount(assignment).max())])
    (HERE/f"encoding_{group}.json").write_text(json.dumps(state,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",type=int,choices=[1,4])
    p.add_argument("native_rc",type=Path)
    a=p.parse_args()
    main(a.group,a.native_rc)
