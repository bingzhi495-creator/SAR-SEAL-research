"""Select new NYC Stripmap looks by metadata support, then verify measured coverage and opaque AIS counts."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.polynomial.polynomial import polyval2d
from scipy.ndimage import binary_erosion,uniform_filter


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT/"ny_bight_oct01_wide_reference"
sys.path[:0]=[str(OLD),str(ROOT/"phase_history_rd")]
import measure_support as m
from sample import FORMATS,calculate,metadata,pvp_array


N=64
MAX=7_000_000
FRACTIONS=tuple(sorted({i/100 for i in range(5,100,5)}|{.18,.82}))
BASELINE=(.18,.50,.82)


def sha(b):
    return sha256(b).hexdigest()


def save(name,value):
    b=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    path=HERE/name
    if path.exists() and path.read_bytes()!=b:
        raise ValueError(f"Existing stage does not match immutable replay: {name}")
    if not path.exists():
        path.write_bytes(b)
    return sha(b)


def model_time(xml):
    channel=xml.find('Channel/Parameters/DwellTimes')
    c,d=(channel.findtext(k) for k in ('CODId','DwellId'))
    return m.poly2(xml.find(f"Dwell/CODTime[Identifier='{c}']/CODTimePoly")),m.poly2(
                   xml.find(f"Dwell/DwellTime[Identifier='{d}']/DwellTimePoly"))


def delay_bins(p,ns):
    aux=m.delay_support(p,ns)
    if aux["validated_delay_bins"]<64:
        return aux,None
    step=float(np.median(p["SCSS"]))
    if max(abs(p["SCSS"]-step))/step>2e-5:
        raise ValueError("PVP candidate is outside the original frequency-spacing tolerance")
    d=np.fft.fftshift(np.fft.fftfreq(aux["shared_frequency_bins"],step))
    d=d[(d>=aux["shared_toa_s"][0]) & (d<=aux["shared_toa_s"][1])]
    return aux,np.array([d[1],d[-2]])


def midrange(p,points,xml,index,delay):
    p_mid={k:v[index:index+1] for k,v in p.items()}
    tx,rx,srp=(p_mid[k][0] for k in ('TxPos','RcvPos','SRPPos'))
    beam=m.beam_gain(points,p_mid["TxPos"],m.antenna(xml,p_mid,"Tx"))[:,0]+m.beam_gain(
        points,p_mid["RcvPos"],m.antenna(xml,p_mid,"Rcv"))[:,0]
    ref=np.linalg.norm(tx-srp)+np.linalg.norm(rx-srp)
    delay_check=(np.linalg.norm(points-tx,axis=1)+np.linalg.norm(points-rx,axis=1)-ref)/m.C
    return ((delay_check>=delay[0])&(delay_check<=delay[1])) & (beam>=-3.)


def locked_support(p,xml,points,wet,dwell_ok,delay):
    proposed=np.zeros(wet.shape,dtype=bool)
    if delay is None:
        return proposed,proposed
    centers=points[wet]
    quick=midrange(p,centers,xml,N//2,delay)
    domain=np.zeros_like(wet)
    domain[wet]=quick
    test=points[domain]
    tx,rx,srp=(p[k] for k in ('TxPos','RcvPos','SRPPos'))
    ref=np.linalg.norm(tx-srp,axis=1)+np.linalg.norm(rx-srp,axis=1)
    trx=m.antenna(xml,p,"Tx")
    rrx=m.antenna(xml,p,"Rcv")
    supports=np.zeros(len(test),dtype=bool)
    for start in range(0,len(test),512):
        sl=slice(start,start+512)
        q=test[sl]
        t=(np.linalg.norm(q[:,None,:]-tx,axis=2)+np.linalg.norm(q[:,None,:]-rx,axis=2)-ref)/m.C
        gain=(m.beam_gain(q,tx,trx)+m.beam_gain(q,rx,rrx)).min(1)
        supports[sl]=(t.min(1)>=delay[0]) & (t.max(1)<=delay[1]) & (gain>=-3.)
    allowed=np.zeros_like(wet)
    allowed[domain]=supports
    kernel=np.rint(13**2*uniform_filter(allowed.astype(float),13,mode='constant') -
                   5**2*uniform_filter(allowed.astype(float),5,mode='constant'))
    qualified=(binary_erosion(allowed)&(kernel>=36))&dwell_ok
    return qualified,domain


def range_echo(src, meta, channel, p, first, width):
    typ=np.dtype(FORMATS[meta[4]])
    b,size=meta[2]["SIGNAL"]
    layer=int(channel.findtext("SignalArrayByteOffset"))
    per=2*width*typ.itemsize
    if layer+(first+N)*per>size:
        raise ValueError("Blind window raw signal exceeds declared channel")
    payload=src.part(b+layer+first*per,N*per)
    a=np.frombuffer(payload,dtype=typ).reshape(N,width,2).astype(np.float64)
    z=(a[:,:,0]+1j*a[:,:,1])*p.get("AmpSF",np.ones(N))[:,None]
    if not np.isfinite(z).all() or not z.real.any() or not z.imag.any():
        raise ValueError("Invalid bounded original FX data")
    return z,sha(payload)


def main():
    r=json.loads((OLD/"radar.json").read_bytes())
    old=json.loads((OLD/"measured_support.json").read_bytes())
    m.VERIFY=r
    m.LIMIT=MAX
    common_clock=tuple(pd.Timestamp(r["tx"]["orbit_aligned_first_middle_last_utc"][i])
                       .to_pydatetime(warn=False) for i in (0,2))
    src=m.Capped(r["public_cphd"])
    src.session.trust_env=False
    works={}
    try:
        meta=metadata(src)
        xml=meta[1]
        channel,=xml.findall('Data/Channel')
        n,ns=r["raw_dimensions"]
        if (int(channel.findtext("NumVectors")),int(channel.findtext("NumSamples")))!=(n,ns):
            raise ValueError("Changed exact Capella waveform shape")
        common,water,X,Y,points,wet,origin,basis=m.prepare_grid(xml)
        cp,dp=model_time(xml)
        cod=polyval2d(X,Y,cp)
        dwell=polyval2d(X,Y,dp)
        center=pd.Timestamp(xml.findtext('Global/Timeline/CollectionStart'))
        offset=r["tx"]["offset_fitted_only_at_center_seconds"]
        windows={}
        def read_look(f):
            first=round(f*(n-1))-N//2
            _,p=pvp_array(src,meta,first,N)
            tx=p["TxTime"]
            if not all(np.isfinite(q).all() for q in p.values()) or "SIGNAL" in p and np.any(p["SIGNAL"]!=1) or np.any(np.diff(tx)<=0):
                raise ValueError("Fixed normal-signal 64 PVP window changed")
            dwell_ok=(tx[0]>=cod-dwell/2)&(tx[-1]<=cod+dwell/2)
            delay,a=delay_bins(p,ns)
            mask,mid=locked_support(p,xml,points,wet,dwell_ok,a)
            interval=tuple((center+pd.to_timedelta(t+offset,unit="s")).to_pydatetime(warn=False) for t in tx[[0,-1]])
            works[f]=(first,p,interval,mask,mid,dwell_ok)
            windows[f]=dict(first=first,valid_geometry_mask_sha256=sha(mask.tobytes()),cells=int(mask.sum()),delay=delay,
                            tx_utc=[t.isoformat() for t in interval])
            print("Metadata",f,first,int(mask.sum()),flush=True)
        for f in FRACTIONS:
            read_look(f)
        for f,d in zip(BASELINE,old["windows"],strict=True):
            previous=d.get("minus3_local_support_and_vendor_dwell_cells")
            if previous is None:
                if d["status"]!="insufficient_shared_delay_support" or d["support_cells"]["usable"]!=0:
                    raise ValueError("Unrecognized published unsupported old look")
                previous=0
            if works[f][0]!=d["start_vector"] or windows[f]["cells"]!=previous:
                raise ValueError(f"Original matched datum support did not reproduce for look {f}")
        coarse=save("coarse.json",dict(original_three_windows_verified=True,looks=windows.copy(),
                    pre_echo_cphd_response_bytes=src.total_read,geometry_only=True,
                    protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes())))
        if sum(w["cells"]>0 for w in windows.values())==1 and windows[.5]["cells"]>0:
            for f in (i/1000 for i in range(455,550,5) if i!=500):
                read_look(f)
        selected=[.5]
        pool=[f for f in windows if f not in BASELINE]
        initial=works[.5][3]
        union=initial.copy()
        max_new={}
        for _ in range(2):
            f=max(pool,key=lambda x:(int((works[x][3]&~union).sum()),-works[x][0]))
            increment=int((works[f][3]&~union).sum())
            if increment==0:
                break
            max_new[f]=increment
            selected.append(f)
            pool.remove(f)
            union|=works[f][3]
        pre=save("geometry_lock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
                 implementation_sha256=sha(Path(__file__).read_bytes()),echo_etag=src.etag,
                 coarse_geometry_sha256=coarse,expanded_protocol_sha256=sha((HERE/"FINE_SCOPE.md").read_bytes()),
                 original_measured_support_receipt_sha256=sha((OLD/"measured_support.json").read_bytes()),
                 grid_map_cells=int(wet.sum()),blind_support_from_pvp_only=True,
                 pre_echo_cphd_response_bytes=src.total_read,all_look_metadata=windows,
                 selected_fractions=selected,max_incremental_cells=max_new,
                 best_conditional_union_cells=int(union.sum()),AIS_or_waveform_used_for_selection=False))
        print("Selected blind based on incremental geometry",selected,max_new,flush=True)
        if not max_new:
            return
        shape_by_window=[]
        report={}
        measured=np.zeros_like(wet)
        for f in selected:
            first,p,clock,prior,mid,within=works[f]
            x,hash_wave=range_echo(src,meta,channel,p,first,ns)
            view=calculate(meta[3],x,p)
            actual,mat,ant=m.window_spectrum(X,Y,points,mid,p,view,xml,meta[3])
            mask=actual["usable"]&within
            if np.any(mask&~prior):
                raise ValueError("A measured support cell is missing from the independent PVP prelock")
            if f==.5 and not np.array_equal(prior,mask):
                raise ValueError("Original 50% real supported grid could not reproduce")
            measured|=mask
            shape_by_window.append((m.mask_polygon(X,Y,mask,common,water,origin,basis),clock))
            report[f]=dict(cells=int(mask.sum()),support_sha256=sha(mask.tobytes()),
                           waveform_sha256=hash_wave,rd_shape=list(view["power"].shape),
                           requested_waveform_bytes=N*ns*4,physical_transform=view["aq"])
            print("Measured real wave",f,"cells",int(mask.sum()),flush=True)
        geom=m.mask_polygon(X,Y,measured,common,water,origin,basis)
        prev=m.mask_polygon(X,Y,initial,common,water,origin,basis)
        echo_commit=save("blind_expansion.json",dict(geometry_lock_sha256=pre,
                 actual_cphd_response_bytes=src.total_read,windows=report,range_only_nominal_map_km2=m.area(water,common),
                 union_unique_cells=int(measured.sum()),acquired_extra_unique_cells=int((measured&~initial).sum()),
                 union_supported_km2=m.area(geom,common),actual_new_supported_km2=m.area(geom.difference(prev),common),
                 absolute_antenna_gain_ground_calibrated=False,AIS_used_before_expansion_lock=False))
        print("Expanded supported water committed",int(measured.sum()),echo_commit,flush=True)
    finally:
        src.close()
    if not (measured&~initial).any():
        return
    stage={}
    intake=m.admit.intake
    md=m.admit.locked_footer()
    target_center=common_clock[0]+(common_clock[-1]-common_clock[0])/2
    with patch.object(intake,"published",lambda key,val:stage.update(val)):
        times,transport=intake.target_times(md,target_center,time.monotonic()+150)
    if not transport.get("complete"):
        raise TimeoutError("Exact NOAA date time pages did not complete under prior 150 s budget")
    times={g:dict(zip(ix,ts)) for g,(ix,ts) in times.items() if ix.size}
    network=m.admit.Transport(transport["accepted_bytes"]+m.admit.FOOTER+8,m.admit.COST)
    rows,geo_counts,_=m.admit.points_by_row(md,times,common,network)
    tracks,_=m.admit.tracks_by_row(md,rows,network)
    old_references=json.loads((OLD/"result.json").read_bytes())["aggregate_references"]
    if m.aggregate(tracks,common,water,common_clock)!=old_references:
        raise ValueError("Exact modeled ordinary NOAA references differ from the published count")
    unique=0
    moving=0
    true_window_roles=[]
    for mask,clock in shape_by_window:
        true_window_roles.append(m.aggregate(tracks,common,mask,clock))
    for key,trail in tracks.items():
        out=[m.aggregate({key:trail},common,mask,clock)["tight_union"] for mask,clock in shape_by_window]
        unique+=int(any(q["civil_water"] for q in out))
        moving+=int(any(q["civil_water_speed_ge_1kn"] for q in out))
    save("reference.json",dict(blind_expansion_sha256=echo_commit,official_projection_bytes=network.receipt(),
         independently_reproduced_original_nominal_truth=True,unique_matched_in_short_window=unique,
         unique_moving_matched_in_short_window=moving,per_short_window_time=true_window_roles,
         civil_records_on_supported_water_using_full_aperture_clock=m.aggregate(tracks,common,geom,common_clock),
         complete_vessel_population_unknown=True,position_identity_or_echo_written=False))
    print("Official matches unique/moving",unique,moving,flush=True)


if __name__=="__main__":
    main()
