"""Recompute independent near-axis 2AE9 water exposure and measured folds."""
from hashlib import sha256
import json
import runpy

import erfa
import numpy as np
from shapely.geometry import box

from sources import API, B, BOUNDS, COLS, GEO, GROUP, HERE, ROOT, SOURCE, TARGET_ROWS, collect, height, load_previous

OLD=runpy.run_path(str(ROOT/"swansea_iw2_absolute_steering"/"measure.py"))
C=GEO.C
GUARD_SAMPLES=98
GUARD_M=50.
POINTING_OFFSETS=(-.05,0.,.05)


def earth(t,final_rows):
    frac=(16*3600+29*60+t)/86400
    day=np.full_like(frac,2460662.5)
    xp,yp,ut,dx,dy=(a+(b-a)*frac for a,b in zip(*final_rows.values(),strict=True))
    arc=np.deg2rad(1/3600)
    uta,utb=erfa.utcut1(day,frac,ut)
    taa,tab=erfa.utctai(day,frac)
    tta,ttb=erfa.taitt(taa,tab)
    x,y,s=erfa.xys06a(tta,ttb)
    c=erfa.c2ixys(x+dx*arc/1000,y+dy*arc/1000,s)
    p=erfa.pom00(xp*arc,yp*arc,erfa.sp00(tta,ttb))
    return erfa.c2tcio(c,erfa.era00(uta,utb),p) @ erfa.bp06(2451545.,0.)[0].T


def wet(raw,tr,lat,lon,threshold):
    x=(lon-tr[0,3])/tr[0,0]
    y=(lat-tr[1,3])/tr[1,1]
    i0=np.floor(x.min(axis=1)).astype(int)
    i1=np.ceil(x.max(axis=1)).astype(int)
    j0=np.floor(y.min(axis=1)).astype(int)
    j1=np.ceil(y.max(axis=1)).astype(int)
    if min(i0.min(),j0.min())<0 or i1.max()>raw.shape[1] or j1.max()>raw.shape[0]:
        raise ValueError("Grid corners leave the actual EMODnet field")
    good=np.isfinite(raw)&(raw>-3000)&(raw<threshold)
    integral=np.pad(good.cumsum(0).cumsum(1),((1,0),(1,0)))
    return integral[j1,i1]-integral[j0,i1]-integral[j1,i0]+integral[j0,i0]==(i1-i0)*(j1-j0)


def slow_power(r,dt,wavelength):
    e=r-r.mean(axis=-1,keepdims=True)
    e-=(e@dt)[...,None]*dt/(dt@dt)
    w=np.hanning(len(dt))
    return abs(np.exp(-4j*np.pi/wavelength*e)@w/sum(w))**2


def domain(scale,focus,chart,tile,source,txs,axes,command,passes,range_limits):
    tr=chart[1]
    cells=GEO.grid(focus,box(*GEO.equal_area(*BOUNDS[:2]),*GEO.equal_area(*BOUNDS[2:])),scale)
    corners=cells*scale
    x=corners[:,0,None]+np.array([0,0,scale,scale])
    y=corners[:,1,None]+np.array([0,scale,0,scale])
    lon,lat=GEO.inverse(x,y)
    z=height(tile,lon,lat)
    water=wet(chart[0],tr,lat,lon,-1)
    water10=wet(chart[0],tr,lat,lon,-10)
    wavelength=C/source["carrier"]
    orbit=source["orbit"]
    initial=np.linalg.norm(GEO.xyz(lon,lat,z)-orbit(np.mean(txs[0])),axis=-1)
    lo,hi=range_limits
    reasonable=np.flatnonzero(water & (initial.min(axis=1)<hi+350) & (initial.max(axis=1)>lo-350))
    dt=txs[0]-np.mean(txs[0])
    names=["range","range_phase","near_axis"]
    for v in command:
        for level in passes:
            names.extend((f"{v}_{level}",f"{v}_{level}_shared"))
    masks={n:np.zeros(len(cells),dtype=bool) for n in names}
    for ids in np.array_split(reasonable,max(1,(len(reasonable)+139)//140)):
        if not len(ids):
            continue
        low={k:np.full(len(ids),np.inf) for k in command}
        high={k:np.full(len(ids),-np.inf) for k in command}
        stable=np.ones(len(ids),dtype=bool)
        coherent=np.ones(len(ids))
        for alt in B:
            xyz=GEO.xyz(lon[ids],lat[ids],z[ids]+alt)
            for tx,baxis in zip(txs,axes,strict=True):
                d,a=GEO.two_way(orbit,xyz,tx)
                stable&=(d.min(axis=(1,2))>lo)&(d.max(axis=(1,2))<hi)
                coherent=np.minimum(coherent,slow_power(d,dt,wavelength).min(axis=1))
                ll,hh=OLD["arrival"](orbit,xyz,tx,baxis)
                for key,value in command.items():
                    low[key]=np.minimum(low[key],(ll-value).min(axis=(1,2)))
                    high[key]=np.maximum(high[key],(hh-value).max(axis=(1,2)))
        q=stable & (coherent>=.5)
        masks["range"][ids]=stable
        masks["range_phase"][ids]=q
        masks["near_axis"][ids]=q & (low["code"]>=-.04) & (high["code"]<=.04)
        for case in command:
            least,most=low[case],high[case]
            for level,(l,h) in passes.items():
                masks[f"{case}_{level}"][ids]=q & (least>=l) & (most<=h)
                allowed=q.copy()
                for off in POINTING_OFFSETS:
                    allowed&=(least-off>=l)&(most-off<=h)
                masks[f"{case}_{level}_shared"][ids]=allowed
    stat={k:dict(cells=int(q.sum()),area_km2=float(q.sum()*scale**2)/1e6,
                 chart_below_minus10_cells=int((q&water10).sum())) for k,q in masks.items()}
    return dict(grid_m=scale,asf_grid_cells=int(len(cells)),standalone_chart_wet_cells=int(water.sum()),
                geoid_m=numbers(z),counts=stat),cells,masks


def numbers(a):
    if not a.size:
        return None
    return np.quantile(a,[0.,.25,.5,.75,1.]).tolist()


def spectral(cells,scale,source,t0,grid,power,origin,step,pri):
    if not len(cells):
        return dict(cells=0,unique_bins=0)
    metric=cells*scale+scale/2
    lon,lat=GEO.inverse(*metric.T)
    z=height(grid,lon,lat)
    coords=GEO.xyz(lon,lat,z)
    path,_=GEO.two_way(source["orbit"],coords,t0)
    t=t0-t0.mean()
    hz=-2*source["carrier"]/C*(path@t)/(t@t)
    bins,width=power.shape
    columns=np.rint((np.mean(path,axis=1)-origin)/step).astype(int)
    rows=np.rint((hz*pri+.5)*bins).astype(int)%bins
    wrong=np.rint((-hz*pri+.5)*bins).astype(int)%bins
    unique=np.unique(np.column_stack((columns,rows,wrong)),axis=0)
    ci,ri,wi=unique.T
    if min(ci)<0 or max(ci)>=width or not np.isfinite(power).all():
        raise ValueError("Spectral centers escaped the physically measured RD map")
    p=power[ri,ci]
    controls={"reverse":power[wi,ci],"minus8":power[(ri-8)%bins,ci],"plus8":power[(ri+8)%bins,ci]}
    out={}
    for k,wrong in controls.items():
        db=10*np.log10(p/wrong)
        means={}
        for idx,z in enumerate(np.array_split(np.arange(width),8)):
            g=(ci>=z[0])&(ci<=z[-1])
            if g.any():
                means[idx]=dict(count=int(g.sum()),contrast_db_median=float(np.median(db[g])))
        out[k]=dict(contrast_db_five_number=numbers(db),center_wins=int(np.count_nonzero(db>0)),bands=means)
    return dict(cells=len(cells),unique_bins=len(ci),whole_power_ratio_summary=out)


def run():
    (h,raw_t,address,packet),(iq,col,echo),(source,gains,ta,q,grd,ann),(depth,tr,dr),(tile,ge),(eo,er),(poly,focus,cm),(water_level,tw)=collect()
    previous,prior_sha=load_previous("LOCK.json")
    if abs(raw_t[0]-SOURCE.sec(focus["start"]))>1.6e-5:
        raise ValueError("Raw first header does not match exact ASF sensing time")
    t=raw_t[TARGET_ROWS]
    if [SOURCE.iso(v) for v in t[[0,-1]]]!=previous["geometry"][1]["acquisition_utc"]:
        raise ValueError("Native 64-pulse timestamps differ from initial receipt")
    OLD["frames"].__globals__["earth"]=earth
    body,alt=OLD["frames"](source["orbit"],t,(ta,q),eo)
    tx=t-h["rank"]*h["pri"]
    txs=(tx,tx-h["swst"])
    axes=[OLD["bracketed_axes"](body,tk) for tk in txs]
    command,epoch,by_code=OLD["read_command"](raw_t,address,source["sweep"])
    variants=dict(code=command,reverse=-command,wrong_focus_first=source["sweep"]*(t-focus["first"]),
                  focused_mid=source["sweep"]*(t-focus["mid"]))
    fs=4*37.53472224e6*3/7
    n=round(fs*h["tx_pulse_length"])
    tf=np.arange(n)/fs
    template=np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*tf+.5*h["tx_ramp_rate"]*tf*tf))/np.sqrt(n)
    rc,rd,check=API["SWANSEA"]["compress"](iq,template)
    step=C/(2*fs)
    origin= C/2*(h["rank"]*h["pri"]+h["swst"]+source["delay"])+step*col
    limits=(origin+GUARD_SAMPLES*step+GUARD_M, origin+(rc.shape[1]-1-GUARD_SAMPLES)*step-GUARD_M)
    if abs(origin-col*step-previous["geometry"][1]["calibrated_range_origin_m"])>.01:
        raise ValueError("Calibration no longer agrees with independent acquisition result")
    results={}
    comparisons={}
    for size in (500,250):
        stats,cells,masks=domain(size,poly,(depth,tr),tile,source,txs,axes,variants,gains,limits)
        results[size]=stats
        print("Grid",size,stats["counts"],flush=True)
        if size==250:
            for scope in ("near_axis","code_3","code_6","range_phase"):
                chosen=cells[masks[scope]]
                comparisons[scope]=spectral(chosen,size,source,tx,tile,abs(rd)**2,origin,step,h["pri"])
    centre_mask=cells[masks["code_6"]]
    gdc=None
    if len(centre_mask):
        centre_coord=GEO.inverse(*(centre_mask*250+125).T)
        height_gdc=height(tile,*centre_coord)
        gdc=OLD["geometry_doppler"](source["orbit"],source["grd"],source,body,t.mean(),
                                    GEO.xyz(*centre_coord,height_gdc))
        gdc["actual_scope"]="250 m code −6 dB chart-wet cell center rays"
    receipts=[packet,dr,er]+echo+ann+ge+cm+tw
    out=dict(state="measured_near_axis_geometry_and_folded_power",protocol_sha256=sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest(),
             prior_public_geometry_lock_sha256=prior_sha, focus=focus,raw_group=GROUP,measured_rows=[554,617],
             measured_utc=[SOURCE.iso(v) for v in t[[0,-1]]],production_input=grd,
             axis_convention_control=alt,azimuth_gain_crossings_deg=gains,whole_group_command=by_code,
             code_epoch_minus_ASF_midpoint_ms=(epoch-focus["mid"])*1e3,geometric_doppler_check=gdc,
             iq_shape=list(iq.shape),matched_filter_shape=list(rc.shape),native_finite_nonzero_rd=int(np.count_nonzero(rd)),
             numeric_checks=check,wave_chunk_columns=COLS,guarded_range_limits_m=limits,
             earth_orientation_rows=eo,tide=water_level,coverage=results,observed_spectral_contrast=comparisons,
             total_external_input_bytes=sum(r["bytes"] for r in receipts),
             received_compressed_wave_bytes=sum(r["bytes"] for r in echo if r.get("data_class")=="echo"),
             receipts=receipts,absolute_measured_electrical_angle_verified=False,
             whole_area_ship_population_metrics=None,simultaneous_ship_identity_labels=0)
    (HERE/"audit.json").write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    run()
