"""Test an orbit- and slant-range-derived slow-time phase correction on fixed historical sea grids."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.fft import fft,fftshift
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"norway_aperture_compare"))
from spectra import LOCAL as PRIOR,old,read,measured_range_compression
from projector import C,geometry,sample_rows
from maps import original,compare

MODES=("unmodified","compensated","opposite_compensation")


@lru_cache(maxsize=1)
def config():
    return original.annotations(), original.orbit()[1]


def periodograms(group):
    rc,headers=measured_range_compression(group)
    annotations,orb=config()
    params=original.prescription(headers,annotations[0])
    source=old.CACHE/str(group)
    clock=read(PRIOR/f"clock_{group}.json")
    time=np.asarray(clock["centres_s"])
    pri=clock["pri_s"]
    cache=old.DATA/HERE.name
    cache.mkdir(exist_ok=True)
    n=128
    starts=np.arange(0,len(rc)-n+1,16)
    assert len(starts)==len(time)==81
    distance=C*(params["physical_range_origin_s"]+np.arange(rc.shape[1])/params["fs"])/2
    speed2=np.sum(orb(time,1)**2,axis=1)
    rates=-2*params["carrier_hz"]/C*speed2[:,None]/distance
    lag=(np.arange(n)-(n-1)/2)*pri
    window=np.hanning(n).astype("f4")[:,None]
    norm=float(np.sum(window.astype(float)**2))
    out_shape=(len(time),n,rc.shape[1]);quality={}
    base=np.load(PRIOR/f"p128_{group}.npy",mmap_mode="r",allow_pickle=False)
    direct_indices=np.arange(0,rc.shape[1],713)
    frequencies=np.array([-n//2,-3,0,11,n//2-1])
    dft=np.exp(-2j*np.pi*frequencies[:,None]*np.arange(n)/n)
    for mode,sign in zip(MODES,[0,-1,1]):
        if sign:
            dest=cache/f"{mode}_{group}.npy"
            temp=dest.with_suffix(".partial.npy")
            spec=np.lib.format.open_memmap(temp,mode="w+",dtype="f4",shape=out_shape)
        equivalent=0.;energy=0.;direct=0.
        for i,start in enumerate(starts):
            phase=np.exp(sign*1j*np.pi*lag[:,None]**2*rates[i]).astype("c8") if sign else 1.
            z=rc[start:start+n]*window*phase
            x=fftshift(fft(z,axis=0),axes=0)
            p=(x.real**2+x.imag**2)/norm
            assert np.isfinite(p).all()
            if sign:spec[i]=p
            else:equivalent=max(equivalent,float(np.max(np.abs(p-base[i]))/np.max(np.abs(p))))
            e=float(np.sum(abs(z)**2,dtype=float))
            energy=max(energy,abs(float(p.sum(dtype=float))*norm/n-e)/e)
            if i in (0,20,40,60,80):
                samples=dft@z[:,direct_indices].astype("c16")
                expected=x[frequencies+n//2][:,direct_indices]
                direct=max(direct,float(np.max(abs(samples-expected))/np.max(abs(samples))))
        assert energy<1e-6 and direct<2e-6 and equivalent<1e-6
        if sign:
            spec.flush();del spec
            temp.replace(dest)
        quality[mode]=dict(max_parseval_relative_error=energy,max_direct_dft_relative_error=direct,
                   original_unmodified_rel_difference=equivalent if sign==0 else None)
    old.write(HERE/f"signal_{group}.json",dict(group=group, common_actual_windows=len(time),fft_bins=n,
        estimated_slope_hz_per_s_quantiles=np.quantile(rates,[0,.25,.5,.75,1]).tolist(),
        fields=quality,uses_references=False))


def project(xyz,source,clock,params,orb):
    t=np.asarray(clock["centres_s"])
    pri=clock["pri_s"];origin=clock["rank_swst_s"];fc=params["carrier_hz"]
    coords=xyz.reshape(-1,3)
    values={k:np.empty(len(coords)) for k in MODES}
    for offset in range(0,len(coords),384):
        region=slice(offset,offset+384)
        tau,f=geometry(coords[region],t,origin,orb,fc)
        columns=(tau-params["physical_range_origin_s"])*params["fs"]
        mask=(columns>=0)&(columns<source[MODES[0]].shape[2]-1)
        assert mask.all()
        for k in MODES:values[k][region]=sample_rows(source[k],f,columns,mask,pri)
    sample=coords[np.linspace(0,len(coords)-1,min(len(coords),128),dtype=int)]
    times=t[[0,40,80]]
    half=127*pri*.5
    low_tau,lo=geometry(sample,times-half,origin,orb,fc)
    high_tau,hi=geometry(sample,times+half,origin,orb,fc)
    mid_tau,_=geometry(sample,times,origin,orb,fc)
    slope=-2*fc/C*np.sum(orb(times,1)**2,axis=1)/(C*mid_tau/2)
    raw=hi-lo
    residual=raw-2*half*slope
    angles=dict(original_absolute_drift_hz_p50_p95=np.quantile(abs(raw),[.5,.95]).tolist(),
         compensated_absolute_drift_hz_p50_p95=np.quantile(abs(residual),[.5,.95]).tolist(),
         range_migration_m_absolute_p50_p95=np.quantile(abs(high_tau-low_tau)*C/2,[.5,.95]).tolist())
    return {k:v.reshape(xyz.shape[:2]).mean(axis=0) for k,v in values.items()},angles


def maps(group,terrain):
    from search import ring_sum,score_grid
    root=old.CACHE/str(group)
    cache=old.DATA/HERE.name
    clock=read(PRIOR/f"clock_{group}.json")
    headers=read(root/"headers.json")["attributes"]["metadata"]
    anns,orb=config()
    _,water,land=original.geometry(group)
    spectra={m:np.load(PRIOR/f"p128_{group}.npy" if m=="unmodified" else cache/f"{m}_{group}.npy",
                        mmap_mode="r",allow_pickle=False) for m in MODES}
    parts={}
    for xml in anns:
        name=xml.parent.name;suffix=name[-4:]
        url=original.S3+original.S3ROOT+name+"/measurement/iw-vh.tiff"
        grid=original.subsample(xml,land if terrain=="land" else water,lambda r,c:original.intensity(url,r,c))
        if grid is None:continue
        valid,xyz,focused,_,_=grid
        if not valid.any():continue
        if terrain=="land":
            keep=np.linspace(0,xyz.shape[1]-1,min(4096,xyz.shape[1]),dtype=int)
            xyz=xyz[:,keep]
        fields,drift=project(xyz,spectra,clock,original.prescription(headers,xml),orb)
        result=dict(physical_cells=xyz.shape[1],drift=drift)
        if terrain=="land":
            focus=focused[valid][keep]
            corr={k:float(spearmanr(v,focus).statistic) for k,v in fields.items()}
            previous=read(HERE.parent/"norway_aperture_compare"/f"land_{group}.json")["parts"][suffix]
            assert abs(corr["unmodified"]-previous["correlation"]["common128"]["signed"])<1e-9
            result["intensity_spearman"]=corr
        else:
            with np.load(root/f"sea_{suffix}.npz") as original_grid:
                core=original_grid["core"]
                assert np.array_equal(valid,original_grid["mask"]) and np.array_equal(focused[valid],original_grid["reference"][valid])
            images={}
            for key,p in fields.items():
                a=np.full(valid.shape,np.nan);a[valid]=p;images[key]=a
                assert (p>0).all()
            with np.load(PRIOR/f"water_{group}_{suffix}.npz") as previous:
                assert np.array_equal(previous["common128"],images["unmodified"],equal_nan=True)
            if core.any():
                n=ring_sum(valid.astype("i4"))
                ref=score_grid(focused,valid,core,n)[core]
                result["local_contrast"]={k:compare(score_grid(v,valid,core,n)[core],ref) for k,v in images.items()}
                result["intensity_spearman"]={k:float(spearmanr(v[core],focused[core]).statistic) for k,v in images.items()}
            result["core_cells"]=int(core.sum())
            np.savez(cache/f"water_{group}_{suffix}.npz",**images)
        parts[suffix]=result
    assert parts
    old.write(HERE/f"{terrain}_{group}.json",dict(group=group,terrain=terrain,positions_used=False,parts=parts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("group",type=int,choices=(30,33))
    p.add_argument("stage",choices=("signal","land","water"));a=p.parse_args()
    if a.stage=="signal":periodograms(a.group)
    else:maps(a.group,a.stage)
