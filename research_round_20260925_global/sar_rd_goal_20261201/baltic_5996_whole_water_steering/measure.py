"""Georeference recorded full-range Baltic window families without tuning from echoes."""
from hashlib import sha256
import json
import runpy

import erfa
import numpy as np
from shapely.geometry import box

from sources import API, BASE, BOUNDS, C, GEO, GROUPS, HERE, SCALE, SOURCE, TARGET_ROWS, collect, load_previous

OLD=runpy.run_path(str(BASE/"swansea_iw2_absolute_steering"/"measure.py"))
POINTING=(-.05,0.,.05)
HEIGHT=(-5.,0.,5.)
SLOW=64
ANGLE_PER_ADDR=.002
ADDR_ZERO=511.5
RANGE_EXTRA=2000.
CAL_GUARD=50.
RANGE_SAMPLES=98
FS=46918402.800000004


def earth(t,rows):
    d=(5*3600+t)/86400
    j=np.full_like(d,2460880.5)
    xp,yp,ut,dx,dy=(u+(v-u)*d for u,v in zip(*rows.values(),strict=True))
    arc=np.deg2rad(1/3600)
    uta,utb=erfa.utcut1(j,d,ut)
    ta,tb=erfa.utctai(j,d)
    tta,ttb=erfa.taitt(ta,tb)
    x,y,s=erfa.xys06a(tta,ttb)
    ci=erfa.c2ixys(x+dx*arc/1000.,y+dy*arc/1000.,s)
    pm=erfa.pom00(xp*arc,yp*arc,erfa.sp00(tta,ttb))
    return erfa.c2tcio(ci,erfa.era00(uta,utb),pm) @ erfa.bp06(2451545.,0.)[0].T


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def altitude(tile,lon,lat):
    x,y=(lon+180)/.25-768,(90-lat)/.25
    i,j=np.floor(x).astype(int),np.floor(y).astype(int)
    if min(i.min(),j.min())<0 or max(i.max(),j.max())>=255:
        raise ValueError("Cell leaves the single bounded EGM96 tile")
    a,b=x-i,y-j
    return (1-b)*((1-a)*tile[j,i]+a*tile[j,i+1])+b*((1-a)*tile[j+1,i]+a*tile[j+1,i+1])


def depth_condition(z,m,lon,lat,cutoff):
    x=(lon-m[0,3])/m[0,0]
    y=(lat-m[1,3])/m[1,1]
    x0,x1=np.floor(x.min(1)).astype(int),np.ceil(x.max(1)).astype(int)
    y0,y1=np.floor(y.min(1)).astype(int),np.ceil(y.max(1)).astype(int)
    if min(x0.min(),y0.min())<0 or x1.max()>z.shape[1] or y1.max()>z.shape[0]:
        raise ValueError("Cell leaves the bounded bathymetry coverage")
    ok=np.isfinite(z)&(z>-3000)&(z<cutoff)
    integral=np.pad(ok.cumsum(0).cumsum(1),((1,0),(1,0)))
    count=integral[y1,x1]-integral[y0,x1]-integral[y1,x0]+integral[y0,x0]
    return count==(x1-x0)*(y1-y0)


def geometry(orbit,target,clock,body_tx,early,late):
    # target is [cell, corner, xyz], clock [cell, 1, pulse].
    position=target[:,:,None,:]
    send=position-orbit(clock)
    ls=np.linalg.norm(send,axis=-1)
    receive=clock+2*ls/C
    for _ in range(4):
        rx=position-orbit(receive)
        rr=(ls+np.linalg.norm(rx,axis=-1))/2
        receive2=clock+2*rr/C
        close=float(np.max(abs(receive2-receive)))
        receive=receive2
    if close>2e-13 or not np.isfinite(rr).all():
        raise ValueError("Two-way native propagation did not converge")
    toff=receive-clock
    if toff.min()<.004 or toff.max()>.008:
        raise ValueError("Received pulse outside bounded attitude interpolation")
    ux=unit(early+(toff[...,None]-.004)/.004*(late-early))
    az1=np.rad2deg(np.arcsin(np.clip(np.sum(unit(send)*body_tx,axis=-1),-1,1)))
    az2=np.rad2deg(np.arcsin(np.clip(np.sum(unit(rx)*ux,axis=-1),-1,1)))
    return rr,np.minimum(az1,az2),np.maximum(az1,az2)


def coherence(rr,clock,w):
    dt=clock-clock.mean(axis=-1,keepdims=True)
    drift=rr-rr.mean(axis=-1,keepdims=True)
    slope=(drift*dt).sum(axis=-1,keepdims=True)/(dt*dt).sum(axis=-1,keepdims=True)
    residual=drift-slope*dt
    taper=np.hanning(SLOW)
    return abs(np.exp(-4j*np.pi/w*residual)@taper/sum(taper))**2


def geometrical_starts(orbit,xyz,clock,baxis,command):
    edge=unit(xyz[:,None,:]-orbit(clock[[0,-1]]))
    ax=np.rad2deg(np.arcsin(np.clip(np.sum(edge*baxis[[0,-1]],axis=-1),-1,1)))
    residual=ax-command[[0,-1]]
    move=residual[:,0]-residual[:,1]
    if min(move)<=0.:
        raise ValueError("Azimuth crossing order disagrees with official forward scan")
    fraction=np.clip(residual[:,0]/move,0.,1.)
    target=clock[0]+fraction*(clock[-1]-clock[0])
    centre=np.searchsorted(clock,target)
    centre=np.minimum(centre,len(clock)-1)
    previous=np.maximum(centre-1,0)
    mid=np.where(abs(clock[centre]-target)<abs(clock[previous]-target),centre,previous)
    return np.clip(mid-SLOW//2,0,len(clock)-SLOW),move


def calculate(g,h,t,address,foot,joint,eo,chart,geoid,rate,delay,receipt_gain,known):
    orbit,ta,quats,carrier=joint
    OLD["frames"].__globals__["earth"]=earth
    bx,frames=OLD["frames"](orbit,t[TARGET_ROWS],(ta,quats),eo)
    clocks=(t-h["rank"]*h["pri"],t-h["rank"]*h["pri"]-h["swst"])
    state=[(tx,OLD["bracketed_axes"](bx,tx)) for tx in clocks]
    actual=(address-ADDR_ZERO)*ANGLE_PER_ADDR
    commands=dict(code=actual,opposite=-actual,focused=rate*(t-foot[1]["focused_mid"]),
                  wrong_head=rate*(t-foot[1]["focused_first"]))
    step=C/(2*FS)
    raw0=C/2*(h["rank"]*h["pri"]+h["swst"])
    rzero=raw0+delay
    lower=rzero+RANGE_SAMPLES*step+CAL_GUARD+RANGE_EXTRA
    upper=rzero+(known-1-RANGE_SAMPLES)*step-CAL_GUARD-RANGE_EXTRA
    cells=GEO.grid(foot[0],box(*GEO.equal_area(*BOUNDS[:2]),*GEO.equal_area(*BOUNDS[2:])),SCALE)
    pos=cells*SCALE
    x=pos[:,0,None]+np.array([0,0,SCALE,SCALE])
    y=pos[:,1,None]+np.array([0,SCALE,0,SCALE])
    lon,lat=GEO.inverse(x,y)
    z=altitude(geoid,lon,lat)
    below=depth_condition(chart[0],chart[1],lon,lat,-1.)
    deep=depth_condition(chart[0],chart[1],lon,lat,-10.)
    starts=np.full(len(cells),-1,dtype=int)
    test=np.flatnonzero(below)
    centres=GEO.xyz(lon[test].mean(1),lat[test].mean(1),z[test].mean(1))
    starts[test],cross=geometrical_starts(orbit,centres,clocks[0],state[0][1][0],actual)
    controlNames=["range","range_phase"]
    for case in commands:
        for db in receipt_gain:
            controlNames.extend([f"{case}_{db}",f"{case}_{db}_shared"])
    mask={k:np.zeros(len(cells),dtype=bool) for k in controlNames}
    worst_phase=1.
    for ids in np.array_split(test,max(1,(len(test)+139)//140)):
        ii=starts[ids,None]+np.arange(SLOW)[None,:]
        limMin={a:np.full(len(ids),np.inf) for a in commands}
        limMax={a:np.full(len(ids),-np.inf) for a in commands}
        stable=np.ones(len(ids),dtype=bool)
        stationary=np.ones(len(ids))
        for sea in HEIGHT:
            points=GEO.xyz(lon[ids],lat[ids],z[ids]+sea)
            for raw_time,(axis,a0,a1,e) in state:
                point_time=raw_time[ii][:,None,:]
                ranges,lo,hi=geometry(orbit,points,point_time,axis[ii][:,None,:,:],a0[ii][:,None,:,:],a1[ii][:,None,:,:])
                stable&=(ranges.min(axis=(1,2))>lower)&(ranges.max(axis=(1,2))<upper)
                stationary=np.minimum(stationary,coherence(ranges,point_time,C/carrier).min(1))
                for key,v in commands.items():
                    cmd=v[ii][:,None,:]
                    limMin[key]=np.minimum(limMin[key],(lo-cmd).min(axis=(1,2)))
                    limMax[key]=np.maximum(limMax[key],(hi-cmd).max(axis=(1,2)))
        if np.any(stable):
            worst_phase=min(worst_phase,float(stationary[stable].min()))
        q=stable&(stationary>=.5)
        mask["range"][ids]=stable
        mask["range_phase"][ids]=q
        for key in commands:
            for db,(a,b) in receipt_gain.items():
                lo,hi=limMin[key],limMax[key]
                mask[f"{key}_{db}"][ids]=q & (lo>=a) & (hi<=b)
                keep=q.copy()
                for offset in POINTING:
                    keep &= (lo-offset>=a)&(hi-offset<=b)
                mask[f"{key}_{db}_shared"][ids]=keep
    sets={k:set(map(tuple,cells[v])) for k,v in mask.items()}
    widx=int(TARGET_ROWS.start)
    same_type=starts==widx
    counts={k:dict(cells=len(v),km2=len(v)*SCALE**2/1e6,deep_cells=int(np.count_nonzero(masks&deep)),
                   fixed_reread_exact_window_cells=int(np.count_nonzero(masks&same_type))) for (k,v),masks in zip(sets.items(),mask.values(),strict=True)}
    out=dict(group=g,focus={k:SOURCE.iso(x) if k!="concept" else x for k,x in foot[1].items()},
             first_last_header_utc=[SOURCE.iso(t[0]),SOURCE.iso(t[-1])],
             first_last_packet_address=[int(address[0]),int(address[-1])],
             selected_aperture_support_cells=int(np.count_nonzero(below)),registered_grid_cells=len(cells),
             guard_range_limits_m=[lower,upper],range_steering_calibration_hypothesis_m=delay,
             retained_phase_min_power=worst_phase,
             resulting_cells=counts,flat_azimuth_sweep_change_deg=[float(cross.min()),float(cross.max())],
             eligible_active_apertures=int(len(np.unique(starts[mask["code_6_shared"]]))),
             selected_window_start_range=[int(min(starts[test])),int(max(starts[test]))],
             body_axis_controls=frames)
    return out,sets


def run():
    items=collect()
    prod=items["production"]
    orbit,ta,quat,carrier,passes,ins,rawprod,p_receipts=prod
    fac,fc=items["catalog"]
    z,m,r=items["chart"]
    tile,ge=items["geoid"]
    eo,rr=items["earth_orientation"]
    ocn,ro=items["ocn_access"]
    old,old_sha=load_previous("signal_validation.json")
    if old["state"]!="both_group_signal_diagnostics_complete" or old["total_received_science_body_bytes"]!=81558617:
        raise ValueError("Ordinary prior full-range waveform results do not verify")
    rate=ins["iw3_azimuth_steering_rate_deg_per_second"]
    # Deliberately use zero nominal delay and a wide explicitly registered allowance.
    per_group={}
    sets={}
    receipts=p_receipts+fc+[r,rr,ro]+ge
    for g in GROUPS:
        h,t,c,rh=items["packets"][g]
        rawcheck=old["groups"][str(g)]
        wave,we=items["witness"][g]
        if abs(t[0]-fac[g][1]["sensing"])>2e-5:
            raise ValueError("Actual raw first pulse differs from ASF full sensing precision")
        q=rawcheck["full64_numerical_processing"]
        if q["time_starts_transformed"]!=1347 or q["time_starts_with_all_range_columns_valid"]!=1347:
            raise ValueError("All actual range columns were not validated at all registered starts")
        if wave["shape"]!=q["native_rd_shape_per_start"]:
            raise ValueError("Witness actual matched range no longer agrees")
        output,index=calculate(g,h,t,c,fac[g],(orbit,ta,quat,carrier),eo,(z,m),tile,rate,0.,passes,wave["shape"][1])
        output["full_range_witness"]=wave
        output["witness_pulses"]=[TARGET_ROWS.start,TARGET_ROWS.stop-1]
        output["verified_family_start_count"]=1347
        per_group[g]=output
        sets[g]=index
        receipts+=rh+we
        print(g,output["resulting_cells"],flush=True)
    aggregate={}
    for k in sets[25]:
        u=sets[25][k]|sets[31][k]
        i=sets[25][k]&sets[31][k]
        aggregate[k]=dict(union_cells=len(u),intersection_cells=len(i),
                          geographic_union_km2=len(u)*SCALE**2/1e6,geographic_intersection_km2=len(i)*SCALE**2/1e6)
    notes=dict(schema="valid_native_range_and_conditional_attitude_coverage",group_results=per_group,geographic_union=aggregate,
               previous_waveform_full_replay_sha256=old_sha,protocol_sha256=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
               native_witness_received_bytes=sum(r["bytes"] for r in receipts if r.get("data_class")=="echo"),
               successful_body_total_bytes=sum(r["bytes"] for r in receipts)+sum(v["bytes"] for v in ocn["paths"].values()),
               actual_production_ancestry=rawprod,state_vectors_source="ESA final precise orbit",
               Earth_orientation=eo,production_gain_edges_deg=passes,
               nonproduction_instrument_successor=ins,nominal_exact_production_aux_ins_verified=False,
               absolute_electronic_pointer_and_electrical_centre_known=False,
               same_time_ocean_rvl_access=ocn,receipts=receipts,concurrent_independent_ship_labels=0,
               actual_engineering_population_metrics=None)
    (HERE/"audit.json").write_text(json.dumps(notes,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
