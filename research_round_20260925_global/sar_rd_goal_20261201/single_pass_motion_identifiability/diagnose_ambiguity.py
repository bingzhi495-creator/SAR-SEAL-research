"""Quantify static-versus-moving range-history ambiguity using the measured Sentinel-1 clock."""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import root

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"october_motion_diagnostic"))
from physical import C,DATA,EPOCH,G2X,GEO,GPS_AT_REF,read,read_historical,write


def ground_position(s,displacement):
    angle=np.degrees(np.arctan2(displacement[...,0],displacement[...,1]))
    distance=np.linalg.norm(displacement,axis=-1)
    lon=np.full(distance.shape,s.ll[0]);lat=np.full(distance.shape,s.ll[1])
    a,b,_=GEO.fwd(lon,lat,angle,distance)
    return np.stack(G2X.transform(a,b,np.zeros_like(distance)),axis=-1)


def distances(s,delta,velocity,offset):
    now=np.atleast_1d(offset)
    xyz=ground_position(s,delta+now[:,None]*velocity)
    phase=s.orbit(s.times+now[:,None])
    return np.linalg.norm(phase-xyz[:,None],axis=2).sum(axis=1)


def observables(s,delta,v,h=0.003):
    val=distances(s,delta,v,[0,-h,h])
    return [val[0],(val[2]-val[1])/(2*h)]


def closer(s,velocity):
    zero=np.zeros(2)
    target=np.array(observables(s,zero,velocity))
    if not np.any(velocity):return zero
    def residual(d):return (np.array(observables(s,d,zero))-target)*[1,100]
    fit=root(residual,s.delta(velocity),jac=lambda d:s.jac*np.array([1,100])[:,None])
    if np.max(abs(residual(fit.x)))>2e-5:
        raise ValueError("Unable to compute same-range, same-rate static solution")
    return fit.x


def excerpt(s):
    desc=DATA/"october_echo_intake/private"
    if s.group!=1:desc=desc/"groups"/str(s.group)
    rows=read(desc/"timing.json")
    offsets=np.array([x["coarse_time"]+x["fine_time"]-GPS_AT_REF for x in rows])-(s.utc-EPOCH.timestamp())
    center=int(np.argmin(abs(offsets)))
    start=center-31
    assert start>=0 and start+64<=len(offsets)
    return offsets,offsets[start:start+64]


def phase_limits(dt,r_difference,carrier):
    coeff=np.polyfit(dt,r_difference,1)
    rel=r_difference-np.polyval(coeff,dt)
    return dict(max_two_way_range_residual_m=float(np.max(abs(r_difference))),
        peak_to_peak_phase_cycles=float(np.ptp(r_difference)*carrier/C),
        phase_cycles_after_removing_line=float(np.max(abs(rel))*carrier/C),
        delta_frequency_hz_p95=float(np.quantile(abs(np.gradient(r_difference,dt))*carrier/C,.95)),
        observed_dt_s=float(np.ptp(dt)))


def main():
    _,sites,_,meta=read_historical()
    result={k:[] for k in ("positive","negative","zero")}
    for captures in sites.values():
        for s in captures:
            full,w=excerpt(s)
            for k,v in zip(result,(s.en,-s.en,np.zeros(2))):
                sd=closer(s,v)
                def comp(t):return distances(s,np.zeros(2),v,t)-distances(s,sd,np.zeros(2),t)
                result[k].append(dict(static_offset_norm_m=float(np.linalg.norm(sd)),
                    actual_64=phase_limits(w,comp(w),s.carrier),full_measured_burst=phase_limits(full,comp(full),s.carrier)))
    assert len(result["positive"])==meta["usable_burst_records"]==16
    assert not any(r["full_measured_burst"]["max_two_way_range_residual_m"] for r in result["zero"])
    summaries={}
    for k,rows in result.items():
        summary={"static_offset_m_p50_p95_max":np.quantile([r["static_offset_norm_m"] for r in rows],[.5,.95,1.]).tolist()}
        for window in ("actual_64","full_measured_burst"):
            summary[window]={v:np.quantile([r[window][v] for r in rows],[.5,.95,1.]).tolist() for v in rows[0][window]}
        summaries[k]=summary
    write(HERE/"results.json",dict(distinct_historical_reference=len(sites),burst_contacts=len(result["positive"]),
       retained_clock_both_endpoints=True,theoretical_point_response=True,observed_echo_stationary_moving_inference=False,
       no_per_vessel_geometry_published=True,summary=summaries))


if __name__=="__main__":
    main()
