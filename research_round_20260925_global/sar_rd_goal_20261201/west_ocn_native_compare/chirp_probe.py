"""Re-read the same physical VV range tracks under three phase-chirp conventions."""
import argparse
import json
from pathlib import Path
import runpy
from collections import defaultdict
from functools import lru_cache
from xml.etree import ElementTree as ET

import numpy as np
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
ref=runpy.run_path(str(HERE/"compare.py"),run_name="ocn_native_chirp_ref")
native,engine=ref["native"],ref["engine"]
DAY=ref["DAY"]
WIDTHS=(64,128,256)
ARMS=("current","without_quadratic","reverse_quadratic","steering","steering_reverse")


@lru_cache(maxsize=16)
def steering_from_annotation(path,wave):
    root=ET.parse(path).getroot()
    angle=np.deg2rad(float(root.findtext(".//azimuthSteeringRate")))
    velocity=np.array([[float(q.findtext(k)) for k in ("x","y","z")]
                       for q in root.findall(".//orbitList/orbit/velocity")])
    assert len(velocity)>4 and np.isfinite(velocity).all()
    speed=float(np.median(np.linalg.norm(velocity,axis=-1)))
    assert 6000<=speed<=8500 and 0<abs(angle)<.1
    return 2*speed*angle/wave


def measure(raw,radar,loc,n):
    center,row,col=loc.T
    rr=col[:,None]+native.TAPS
    offsets=np.arange(-n//2,n//2)
    time=center.astype(int)[:,None]+offsets
    bins,_,_=native.radar.phase_coordinates(radar,time[:,:,None],row[:,None,None],rr[:,None,:])
    good=np.all((bins>=0)&(bins<511),axis=(1,2))&(time[:,0]>=0)&(time[:,-1]<len(raw))
    geo=radar[0]
    good &= np.all(geo.valid(geo.pulse(row)[:,None],rr),axis=1)
    if not good.any():
        return np.empty((0,len(ARMS))),np.empty(0),good
    times=time[good]
    idx=bins[good].astype(int)
    frac=bins[good]-idx
    y=(1-frac)*raw[times[:,:,None],idx]+frac*raw[times[:,:,None],idx+1]
    mid=center[good]-.5
    lag=times-mid[:,None]
    _,f,k=native.radar.phase_coordinates(radar,mid[:,None],row[good,None],rr[good])
    linear=lag[:,:,None]*f[:,None,:]
    quadratic=.5*k[:,None,:]*lag[:,:,None]**2
    response=[]
    steer=steering_from_annotation(radar[0].safe_path,radar[3])
    beam_chirp=.5*steer*(lag[:,:,None]/radar[1])**2
    for charge in (quadratic,0.,-quadratic,beam_chirp,-beam_chirp):
        signal=y*np.exp(-2j*np.pi*(linear+charge))
        spectrum=ref["readout"](np.repeat(signal[:,None],2,axis=1))[:,:,1]
        phi=np.angle((spectrum*np.exp(2j*np.pi*ref["FREQ"])).sum(-1))
        prf=radar[1]
        response.append(ref["wrap"]((phi[:,1]-phi[:,0])*prf/(2*np.pi),prf))
    model_hz_s=np.median(k[:,native.FAR],axis=1)*radar[1]**2
    return np.column_stack(response),model_hz_s,good


def run(data,day=DAY):
    candidates=engine.original(data,day,"full")
    high=candidates[candidates[:,0]>=ref["CUT"]]
    sites=high[:,1:].astype(int)
    files,_=native.radar.raw_paths(day)
    assignment,sensors=native.choose_crops(day,sites,files)
    groups=defaultdict(list)
    for i,(key,coord,_) in assignment.items():
        groups[key].append((i,coord))
    measured=np.full((len(high),len(WIDTHS),len(ARMS)),np.nan)
    slopes=np.full_like(measured,np.nan)
    model=np.full((len(high),len(WIDTHS)),np.nan)
    steering=np.full(len(high),np.nan)
    for key,records in groups.items():
        _,_,vv,_,_=files[key]
        signal=np.load(vv,mmap_mode="r",allow_pickle=False)
        radar=sensors[key][0]
        for start in range(0,len(records),40):
            ids,loc=map(np.asarray,zip(*records[start:start+40]))
            for j,n in enumerate(WIDTHS):
                df,rate,valid=measure(signal,radar,loc,n)
                np_idx=ids[valid]
                measured[np_idx,j]=df
                slopes[np_idx,j]=df*radar[1]/(n/2)
                model[np_idx,j]=rate
                steering[np_idx]=steering_from_annotation(radar[0].safe_path,radar[3])
    same=np.isfinite(measured).all(axis=(1,2))
    q=ref["quantile"]
    stages={}
    for j,n in enumerate(WIDTHS):
        x=measured[same,j]
        m=model[same,j]
        v=slopes[same,j]
        norms={}
        for k,name in enumerate(ARMS):
            norms[name]={"absolute_halves_difference_hz":q(abs(x[:,k])),
                         "signed_halves_difference_hz":q(x[:,k]),
                         "empirical_rate_hz_s":q(v[:,k]),
                         "data_to_model_rate_ratio":q(v[:,k]/m),
                         "rank_correlation_rate_with_annotation":float(spearmanr(v[:,k],m).statistic),
                         "half_agreement_within_10_25_50_hz":[int((abs(x[:,k])<=a).sum()) for a in (10,25,50)]}
        stages[str(n)]={"measurement":norms,"annotation_rate_hz_s":q(m)}
    return {"same_vv_support":int(same.sum()),"day":day,"by_window":stages,
        "steering_rate_annotation_hz_s":q(steering[same]),
        "fixed_range_tracks":True,"linear_phase_fixed":True,"object_identity_used":False,
        "formal_confirmation_scored":False}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("--output",type=Path,default=HERE/"chirp_results.json")
    a=cli.parse_args()
    result=run(a.data)
    baseline=json.loads((HERE/"windows.json").read_text())["common_across_widths"]["common_measured"]
    for length in WIDTHS:
        expected=baseline[str(length)]["median_bounds_disagreement_hz"]
        got=result["by_window"][str(length)]["measurement"]["current"]["absolute_halves_difference_hz"]
        np.testing.assert_allclose(got,expected,rtol=1e-12,atol=1e-9)
    engine.save(a.output,result)
