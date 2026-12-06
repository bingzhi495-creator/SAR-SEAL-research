"""Compare a matched physical Doppler bandwidth on the common RD object cohort."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIOUS = ROOT/"native_rd_equal_object_aperture"
PARENT = ROOT/"native_rd_parent_teacher"
LENGTHS = (8,16,32,64,128)
BANDS = (3,12,48)
METHODS = ("physics_peak","physics_pool","dense_3","dense_12","dense_48","dense_matched")
DFFT = 128
FILES = ("lock.json","results.json")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path,value):
    path.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def packed_power(x):
    if x.shape not in {(w,33) for w in LENGTHS} or not np.isfinite(x).all():
        raise ValueError("Expected a finite original window with 33 range samples")
    weighted = x.astype(np.complex128)*np.hanning(len(x))[:,None]
    return np.abs(np.fft.fftshift(np.fft.fft(weighted,n=DFFT,axis=0,norm="ortho"),axes=0))**2


def spectral_average(power, n):
    if not 1<=n<=len(power):
        raise ValueError("Invalid filter width in the fixed Doppler grid")
    left=n//2
    shifts=np.arange(-left,left+1)
    weights=np.ones(len(shifts))
    if n%2==0:
        weights[[0,-1]]=.5
    return np.einsum("b,bfr->fr",weights/n,np.stack([np.roll(power,int(s),axis=0) for s in shifts]))


def views(window, base):
    n=len(window)
    inherited,e=base["rd_features"](window)
    p=packed_power(window)
    dense_energy=np.sum(np.abs(window*np.hanning(n)[:,None])**2)
    assert abs(p.sum()/dense_energy-1)<1e-12 and e<1e-12
    cap=max(float(p.mean())*1e-12,np.finfo(float).tiny)
    side=p[:,np.r_[0:11,22:33]]
    noise=max(float(np.quantile(side,.75)),cap)
    range_average=sliding_window_view(p[:,13:20],3,axis=1).mean(axis=-1)
    dense=[10*np.log10(max(float(spectral_average(range_average,b).max()),cap)/noise)
           for b in BANDS+(3*DFFT//n,)]
    return np.r_[inherited[:2],dense]


def cohort(project,data):
    sys.path.insert(0,str(PARENT))
    reader=runpy.run_path(str(PARENT/"materialize.py"))
    base=runpy.run_path(str(PREVIOUS/"study.py"))
    rows,_=reader["ordinary_selected"](project,data)
    assert len(rows)==306
    ordinary=[[],[],[],[]]
    for row in rows:
        sig=np.load(row["anchor"][3],mmap_mode="r",allow_pickle=False)[row["bounds"][0]]
        payload=[views(base["centered"](sig,n),base) for n in LENGTHS]
        for r,value in zip(ordinary,(payload,row["label"],row["day"],row["iw"]),strict=True):
            r.append(value)
    return [np.asarray(r) for r in ordinary]


def compare(data, project, out):
    x,y,days,beam=cohort(project,data)
    api=runpy.run_path(str(PARENT/"evaluate.py"))
    fit=np.isin(days,sorted(api["FIT"]))
    held=np.isin(days,sorted(api["HELD"]))
    api["require_parent_counts"](y[fit],days[fit],api["FIT"],(93,44))
    old=read(PREVIOUS/"lock.json")
    old_result=read(PREVIOUS/"results.json")
    operating={}
    for j,n in enumerate(LENGTHS):
        for i,method in enumerate(METHODS):
            key=f"{method}/{n}"
            fit_values=x[fit,j,i]
            if method.startswith("physics"):
                fit_values=np.tile(fit_values,(3,1)).mean(axis=0)
            threshold, point=api["best_at_recall"](y[fit],fit_values,api["minimum_ship_hits"](93))
            operating[key]=dict(threshold=threshold,fold_out=point)
            if method.startswith("physics"):
                assert operating[key]==old["choices"][key]
    lock=out/"lock.json"
    save(lock,dict(protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),previous_lock_sha256=digest(PREVIOUS/"lock.json"),
                   fitting_objects=int(fit.sum()),rules=operating,fit_parent_count=5,formal_confirmation_scored=False))
    api["require_parent_counts"](y[held],days[held],api["HELD"],(119,37))
    results={}
    for j,n in enumerate(LENGTHS):
        for i,name in enumerate(METHODS):
            key=f"{name}/{n}"
            q=api["checkpoint"](y[held],np.tile(x[held,j,i],(3,1)),days[held],beam[held],operating[key]["threshold"])
            if name.startswith("physics"):
                assert q==old_result["by_arm"][key]
            else:
                q["ranking"].pop("cross_seed")
            results[key]=q
    save(out/"results.json",dict(lock_sha256=digest(lock),formal_confirmation_scored=False,by_arm=results,
                                 actual_historical_objects=156,old_native_arms_exact=True,bands_in_128_point_grid=BANDS))
    print("Compared",len(results),"aperture and physical-bandwidth combinations.",flush=True)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if any((HERE/f).exists()!=a.verify for f in FILES):
        p.error("Check expected first-run or verification receipts")
    with TemporaryDirectory(prefix="native_equal_band_",dir=a.data) as scratch:
        work=Path(scratch)
        compare(a.data,a.project,work)
        for n in FILES:
            if a.verify:
                if (work/n).read_bytes()!=(HERE/n).read_bytes():
                    raise ValueError(f"Independent bandwidth comparison differed: {n}")
            else:
                (work/n).replace(HERE/n)
    if a.verify:
        save(HERE/"verification.json",dict(byte_exact={n:digest(HERE/n) for n in FILES},
                                          formal_confirmation_scored=False))


if __name__=="__main__":
    main()
