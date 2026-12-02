"""Blind matched geographic windows with the exact four native-grid donors of every physical sample."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent;PUB=HERE.parent;BASE=PUB.parent;DATA=BASE/HERE.name
sys.path.insert(0,str(PUB/"newark_axis_tolerance"))
from eval_sources import FROM,TO,GEOD,day_info,pvp,directions
READ=lambda p: json.loads(p.read_bytes())
DAYS=("23","28");CPI=(64,128,256);ARMS=("rd","opposite_rd","frequency_shift_rd","focused")
S=24.;Y,X=np.mgrid[-4:5,-4:5]; OFF=np.column_stack((X.ravel(),Y.ravel()))*S

def source_files(day,n):
    base=BASE/("newark_longer_cpi"+day)
    folder=base/(str(n) if day=="23" else f"n{n}")
    return folder/("combined_plane.npz" if day=="23" else "plane.npz"),folder/"water_domain.npz"

def morton(x,y):
    n=0
    for bit in range(32):
        n|=((int(x)>>bit)&1)<<(2*bit)
        n|=((int(y)>>bit)&1)<<(2*bit+1)
    return n

def rowcols(query,x,y,active):
    """Undo the published non-axis-aligned projected grid by solving its forward bilinear transform."""
    h,w=x.shape;rr,cc=np.indices(x.shape)
    fit=np.linalg.lstsq(np.stack([np.ones(x.size),cc.ravel(),rr.ravel()],axis=1),np.stack([x.ravel(),y.ravel()],axis=1),rcond=None)[0]
    pos=(query-fit[0])@np.linalg.inv(fit[1:])
    for _ in range(3):
        ir=np.clip(np.floor(pos[:,1]).astype(int),0,h-2);jc=np.clip(np.floor(pos[:,0]).astype(int),0,w-2)
        a,b=pos[:,0]-jc,pos[:,1]-ir
        inds=np.stack([ir*w+jc,ir*w+jc+1,(ir+1)*w+jc,(ir+1)*w+jc+1],axis=1)
        coef=np.stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b],axis=1)
        nodes=np.stack([x.ravel()[inds],y.ravel()[inds]],axis=-1)
        mapped=np.einsum("ip,ipj->ij",coef,nodes)
        error=query-mapped
        delta_col=(nodes[:,1]-nodes[:,0])*(1-b[:,None])+(nodes[:,3]-nodes[:,2])*b[:,None]
        delta_row=(nodes[:,2]-nodes[:,0])*(1-a[:,None])+(nodes[:,3]-nodes[:,1])*a[:,None]
        jac=np.stack([delta_col,delta_row],axis=-1)
        pos+=np.linalg.solve(jac,error[...,None])[...,0]
    valid=(coef>=-1e-10).all(1)&(coef<=1+1e-10).all(1)&active.ravel()[inds].all(1)
    assert np.max(np.linalg.norm(error[valid],axis=1),initial=0)<1.e-5
    return inds,coef,valid,np.linalg.norm(error,axis=1)

def kernel_direction(day,ll):
    # Convert the geodetic physical direction into the common UTM grid orientation.
    ctx=day_info(day);p,_=pvp(ctx);en=directions(ll,p)
    angle=np.rad2deg(np.arctan2(en[:,0],en[:,1]))
    gx,gy,_=GEOD.fwd(*ll.T,angle,np.full(len(ll),100.))
    dx,dy=TO.transform(gx,gy);x,y=TO.transform(*ll.T)
    v=np.column_stack((dx-x,dy-y))
    return v/np.linalg.norm(v,axis=1)[:,None]

def commit_fields():
    DATA.mkdir(exist_ok=True,parents=True);grids={}
    for d in DAYS:
        planes=[]
        for n in CPI:
            file,water=source_files(d,n)
            with np.load(file) as z:planes.append({k:z[k] for k in ARMS})
            with np.load(water) as z:
                current=z["scoreable"]
                if n==64:
                    mask=current.copy();x=z["center_x"];y=z["center_y"]
                else:
                    assert np.array_equal(mask,current) and np.array_equal(x,z["center_x"]) and np.array_equal(y,z["center_y"])
        grids[d]=(x,y,mask,planes)
    low=np.max([[a[m].min(),b[m].min()] for a,b,m,_ in grids.values()],axis=0)
    high=np.min([[a[m].max(),b[m].max()] for a,b,m,_ in grids.values()],axis=0)
    anchors=np.mgrid[np.ceil(low[0]/240):np.floor(high[0]/240)+1,np.ceil(low[1]/240):np.floor(high[1]/240)+1].reshape(2,-1).T.astype(int)
    local=anchors-anchors.min(axis=0);order=np.argsort([morton(i,j) for i,j in local],kind="stable");anchors=anchors[order]*240.
    query=(anchors[:,None,:]+OFF).reshape(-1,2);good=np.ones(len(anchors),dtype=bool);source={};errs={}
    for d,(x,y,mask,planes) in grids.items():
        inds,coef,valid,resid=rowcols(query,x,y,mask)
        source[d]=(inds.reshape(-1,81,4),coef.reshape(-1,81,4))
        good &=valid.reshape(-1,81).all(1)
        errs[d]=float(resid[valid].max())
    select=[];used={d:set() for d in DAYS}
    for i in np.flatnonzero(good):
        cores={d:set(source[d][0][i].ravel()) for d in DAYS}
        if any(cores[d]&used[d] for d in DAYS):continue
        for d in DAYS:used[d].update(cores[d])
        select.append(i)
    K=8 if len(select)>=8 else 4
    size=len(select)//K*K
    if size==0:raise ValueError("Insufficient physically complete nonoverlapping patches for four choices")
    records=dict(bounding_integer_grid=len(anchors),valid_complete_two_dates=int(good.sum()),discarded_incomplete=int((~good).sum()),
             removed_actual_shared_donor_pixels=int(good.sum()-len(select)),unmatched_tail=len(select)-size,K=K,used=size,groups=size//K,
             physical_step_m=24,center_spacing_min_m=240,nominal_patch_summed_km2=size*(9*24)**2/1e6,
             original_physical_water_same_centers_every_day=True,independent_earth_mapping_residual_max_m=errs,
             no_model_weights_network_or_vessel_reference=True)
    select=np.asarray(select[:size]);xy=anchors[select]
    cache=dict(xy=xy)
    ll=np.column_stack(FROM.transform(*xy.T))
    for d,(x,y,mask,planes) in grids.items():
        ids=source[d][0][select];weights=source[d][1][select]
        cache[d+"_range_dir"]=kernel_direction(d,ll)
        for j,n in enumerate(CPI):
            for k in ARMS:
                f=planes[j][k].ravel()[ids]
                assert np.isfinite(f).all() and np.all(f>0)
                cache[f"{d}_{n}_{k}"]=10*np.log10((f*weights).sum(axis=-1))
        assert all(np.array_equal(cache[f"{d}_64_focused"],cache[f"{d}_{n}_focused"]) for n in CPI)
        records["donor_pixels_"+d]=len(np.unique(ids))
    np.savez_compressed(DATA/"paired.npz",**cache)
    records["private_blind_archive_sha256"]=sha256((DATA/"paired.npz").read_bytes()).hexdigest()
    (HERE/"support.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":commit_fields()
