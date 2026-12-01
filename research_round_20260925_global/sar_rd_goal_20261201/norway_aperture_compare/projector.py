"""Apply the same static-ground Doppler geometry at both physical FFT bin spacings."""
import numpy as np

C=299792458.


def geometry(points,t,origin,orbit,fc):
    tx,vt=orbit(t-origin),orbit(t-origin,1)
    rx,vr=orbit(t),orbit(t,1)
    a=tx-points[:,None,:]
    rt=np.linalg.norm(a,axis=-1)
    delta=2*rt/C-origin
    b=rx+vr*delta[:,:,None]-points[:,None,:]
    rr=np.linalg.norm(b,axis=-1)
    rate=np.einsum("ijk,jk->ij",a,vt)/rt+np.einsum("ijk,jk->ij",b,vr)/rr
    return (rt+rr)/C,-fc*rate/C


def sample_rows(power,freq,range_col,valid,pri,sign=1,permutation=None,marginal=None):
    nframe,nfreq,nr=power.shape
    w=np.arange(nframe)
    lo0=np.floor(range_col).astype(int)
    frac_r=range_col-lo0
    lo=np.clip(lo0,0,nr-2)
    if marginal is None:
        frac_bin=sign*freq*pri*nfreq+nfreq/2
        left=np.floor(frac_bin).astype(int)
        frac_f=frac_bin-left
        a,b=left%nfreq,(left+1)%nfreq
        if permutation is not None:
            a,b=permutation[w,a],permutation[w,b]
        low=(1-frac_f)*power[w,a,lo]+frac_f*power[w,b,lo]
        high=(1-frac_f)*power[w,a,lo+1]+frac_f*power[w,b,lo+1]
    else:
        low,high=marginal[w,lo],marginal[w,lo+1]
    out=(1-frac_r)*low+frac_r*high
    return (out*valid).sum(axis=1)/np.maximum(valid.sum(axis=1),1)


def project(p64,p128,xyz,old_clock,common_clock,params,orbit,controls):
    t=np.array(old_clock["centres_s"])
    assert len(t)==85 and np.array_equal(t[2:-2],common_clock["centres_s"])
    assert p64.shape[:2]==(85,64) and p128.shape==(81,128,p64.shape[2])
    coords=xyz.reshape(-1,3)
    modes=("signed","opposite","shuffle","marginal") if controls else ("signed",)
    data={"old64":p64,"common64":p64[2:-2],"common128":p128}
    outputs={name:{m:np.empty(len(coords)) for m in modes} for name in data}
    support_all=np.zeros((2,len(coords)),dtype="u1")
    if controls:
        perms={}
        for name,a in data.items():
            rng=np.random.default_rng(20261201)
            perms[name]=np.stack([rng.permutation(a.shape[1]) for _ in range(len(a))])
        means={name:a.mean(axis=1,dtype=float) for name,a in data.items()}
    pri=old_clock["pri_s"];origin=old_clock["rank_swst_s"];fc=params["carrier_hz"]
    for i in range(0,len(coords),384):
        region=slice(i,min(i+384,len(coords)))
        tau,freq=geometry(coords[region],t,origin,orbit,fc)
        r=(tau-params["physical_range_origin_s"])*params["fs"]
        valid=(r>=0)&(r<p64.shape[2]-1)
        for name,source in data.items():
            common=name!="old64"
            ft,rc,v=(freq[:,2:-2],r[:,2:-2],valid[:,2:-2]) if common else (freq,r,valid)
            support_all[int(common),region]=v.sum(axis=1)
            for m in modes:
                outputs[name][m][region]=sample_rows(source,ft,rc,v,pri,sign=(-1 if m=="opposite" else 1),
                           permutation=perms[name] if m=="shuffle" else None,marginal=means[name] if m=="marginal" else None)
    for group in outputs.values():
        for m,values in group.items():group[m]=values.reshape(xyz.shape[:2]).mean(axis=0)
    support_min=support_all.reshape(2,*xyz.shape[:2]).min(axis=1)
    # Deterministic geometry check at a subset of grid points, at the first, middle,
    # and last frame center. Signed drift is computed within each aperture independently.
    some=coords[np.linspace(0,len(coords)-1,min(128,len(coords)),dtype=int)]
    drift={}
    center=t[[2,42,82]]
    for n in (64,128):
        half=(n-1)*pri/2
        _,f0=geometry(some,center-half,origin,orbit,fc)
        _,f1=geometry(some,center+half,origin,orbit,fc)
        delta=np.abs(f1-f0)
        drift[str(n)]={"absolute_drift_hz_p50_p95":np.percentile(delta,[50,95]).tolist(),
                       "drift_fft_bins_p50_p95":np.percentile(delta*pri*n,[50,95]).tolist()}
    return outputs,support_min,drift
