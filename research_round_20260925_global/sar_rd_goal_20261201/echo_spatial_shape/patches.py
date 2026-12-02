"""Make same-support physical 2D response features around fixed anchor positions."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path.insert(0,str(PUBLIC/"echo_native_confirmation"))
import confirm_native as base
phase=base.phase
AXIS=np.arange(-4,5)
POINTS=np.array([(a,b) for a in AXIS for b in AXIS])
R2=np.sum(POINTS*POINTS,axis=1)
CORE=np.array([np.flatnonzero(np.all(POINTS==v,axis=1))[0] for v in phase.CORE])
RING=np.array([np.flatnonzero(np.all(POINTS==v,axis=1))[0] for v in phase.RING])
INNER=R2<=9


def morph(power):
    # Array [anchors, polarity, grid points]. Normalize within each polarity.
    background=np.median(power[:,:,RING],axis=2,keepdims=True)
    assert (background>0).all()
    weight=np.maximum(np.log(np.maximum(power[:,:,INNER]/background,1e-12)),0.).mean(axis=1)
    mass=weight.sum(1)
    normalized=weight/np.maximum(mass[:,None],1e-12)
    xy=POINTS[INNER].astype(float)
    center=normalized@xy
    delta=xy[None,:,:]-center[:,None,:]
    covariance=np.einsum("bp,bpi,bpj->bij",normalized,delta,delta)
    eigen=np.linalg.eigvalsh(covariance)
    spread=eigen.sum(1)
    return np.column_stack((np.log1p(mass),np.linalg.norm(center,axis=1),
        np.sqrt(np.maximum(spread,0.)),(eigen[:,1]-eigen[:,0])/np.maximum(spread,1e-12),
        normalized.max(1)))


def radial_scramble(power):
    random=np.random.default_rng(93271)
    out=power.copy()
    for ring in np.unique(R2):
        idx=np.flatnonzero(R2==ring)
        order=np.argsort(random.random((len(power),len(idx))),axis=1)
        for pol in range(power.shape[1]):
            out[:,pol,idx]=np.take_along_axis(power[:,pol,idx],order,axis=1)
    return out


def computed(pointwise):
    true=pointwise[:,:,:,1]
    radial=radial_scramble(true)
    return np.stack([morph(x) for x in (true,pointwise[:,:,:,2],pointwise[:,:,:,3],radial)],axis=1)


def patches(day, calls, known, reference, *, render=phase.strength,
            summarize=computed, feature_shape=(4,5)):
    sys.path.insert(0,str(PUBLIC/"west_complete_rd_fallback"))
    from extract_native import choose_native_crops, physical_locations, radar
    sys.path.insert(0,str(PUBLIC/"local_focus_kernel_feasibility"))
    import footprint as local
    n=len(calls)
    found=np.zeros(n,bool)
    features=np.full((n,*feature_shape),np.nan)
    if not known.any():
        return features,found,dict(accepted_13_points=0,complete_81_points=0)
    anchor=calls[:,1:].astype(int)
    group=defaultdict(list)
    inventory,_=radar.raw_paths(day)
    saved,prms=choose_native_crops(day,anchor,inventory)
    active=np.flatnonzero(known)
    chosen_points=(anchor[active,None,:]+POINTS[None,:,:]).reshape(-1,2)
    _,lon,lat,_=physical_locations(day,chosen_points)
    for row,i in enumerate(active):
        name,coord,width,_,_=saved[i]
        assert width==256
        seg=slice(row*81,(row+1)*81)
        geo=prms[name][1][0]
        y,x=radar.inverse_bilinear(geo,lat[seg],lon[seg])
        if np.any(np.minimum.reduce((y,x,511-y,511-x))<0):
            continue
        center=np.rint(geo.pulse(y)+.5).astype(int)
        full,inside=radar.window_support(prms[name],center,y,x,inventory[name][1])
        if full[:,-1].all():
            group[name].append((i,np.column_stack((center,y,x)),bool(inside[:,-1].all())))

    distinct=0
    num_nominal=0
    max_error=0.
    for name,chosen in group.items():
        _,_,vv,vh,_=inventory[name]
        with_pol=[]
        xyz=np.concatenate([c for _,c,_ in chosen])
        for path,prm in zip((vv,vh),prms[name]):
            raw=np.load(path,mmap_mode="r",allow_pickle=False)
            response,closed=render(raw,xyz,prm,radar,local)
            assert closed<1e-8
            with_pol.append(response.reshape(len(chosen),81,-1))
            distinct+=1
        values=np.stack(with_pol,axis=1)
        ids=np.array([i for i,_,_ in chosen])
        block=values[:,:,np.r_[CORE,RING],:4].reshape(-1,13,4)
        verify=phase.numerical_contrasts(block).reshape(len(ids),2,4).mean(1)
        rate=float(np.max(np.abs(verify-reference[ids])))
        max_error=max(max_error,rate)
        assert np.all(np.isfinite(values)) and (values>0).all() and rate<1e-10
        features[ids]=summarize(values)
        found[ids]=True
        num_nominal+=sum(x[2] for x in chosen)
    return features,found,dict(accepted_13_points=int(known.sum()),complete_81_points=int(found.sum()),
        complete_81_nominal=num_nominal,independent_scalar_checks=distinct,maximum_existing_13_point_gap=max_error)
