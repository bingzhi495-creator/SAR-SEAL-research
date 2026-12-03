"""Measure cross-subaperture recurrence after separating RD marginal power."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
ARMS=("marginal","geometric_joint","steering_joint","steering_wrong_frequency","steering_wrong_range")
N=256
TAPER=np.hanning(64)
TARGET=np.arange(2,7)
EPS=1e-25


def maps(samples):
    x=samples.reshape(-1,4,64,9)
    f=np.fft.fft(x*TAPER[None,None,:,None],axis=2)[...,TARGET]
    p=abs(f)**2
    p=p/np.maximum(p.sum(axis=(2,3),keepdims=True),EPS)
    freq=p.sum(axis=3,keepdims=True)
    distance=p.sum(axis=2,keepdims=True)
    expected=freq*distance
    remainder=(p-expected)/np.sqrt(expected+.1/(64*5))
    return freq[...,0],distance[:,:,0],remainder


def similarity(left,right):
    u,v=(a.reshape(len(a),-1) for a in (left,right))
    return (u*v).sum(1)/np.maximum(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1),EPS)


def halves(x):
    return x[:,::2].mean(1),x[:,1::2].mean(1)


def recurrence(geometric,steered):
    _,_,baseline=maps(geometric)
    f,r,actual=maps(steered)
    a,b=halves(actual)
    ff=halves(f-1/64)
    rr=halves(r-1/5)
    marginal=.5*(similarity(*ff)+similarity(*rr))
    return np.column_stack((marginal,similarity(*halves(baseline)),similarity(a,b),
                            similarity(a,np.roll(b,16,axis=1)),
                            similarity(a,np.roll(b,2,axis=2))))


def measure(raw,radar,coords,native,steer,broadband):
    t0,row,col=coords.T
    target=col[:,None]+native.TAPS
    times=t0.astype(int)[:,None]+np.arange(-N//2,N//2)
    bins,_,_=native.radar.phase_coordinates(radar,times[:,:,None],row[:,None,None],target[:,None])
    good=(times[:,0]>=0)&(times[:,-1]<len(raw))&np.all((bins>=0)&(bins<511),axis=(1,2))
    geo,prf,_,wave,*_=radar
    good &= np.all(geo.valid(geo.pulse(row)[:,None],target),axis=1)
    out=np.full((len(coords),1+len(ARMS)),np.nan)
    if good.any():
        t=times[good]
        bins=bins[good]
        left=bins.astype(int)
        part=bins-left
        y=raw[t[:,:,None],left]*(1-part)+raw[t[:,:,None],left+1]*part
        mid=t0[good]-.5
        lag=t-mid[:,None]
        _,f,k=native.radar.phase_coordinates(radar,mid[:,None],row[good,None],target[good])
        linear=f[:,None,:]*lag[:,:,None]
        q=.5*lag[:,:,None]**2
        geometric=y*np.exp(-2j*np.pi*(linear+k[:,None,:]*q))
        steering=y*np.exp(-2j*np.pi*(linear+steer(geo.safe_path,wave)/prf**2*q))
        out[good]=np.column_stack((broadband(y),recurrence(geometric,steering)))
    return out


def extract_day(day,needed,native,steer,broadband):
    scopes=tuple(needed)
    coordinates=np.vstack([needed[s] for s in scopes]).astype(int)
    unique,ix=np.unique(coordinates,axis=0,return_inverse=True)
    sources,_=native.radar.raw_paths(day)
    chosen,geometry=native.choose_crops(day,unique,sources)
    groups=defaultdict(list)
    for i,(key,coord,_) in chosen.items():
        groups[key].append((i,coord))
    values=np.full((len(unique),1+len(ARMS)),np.nan)
    beam=np.zeros(len(unique),np.uint8)
    for key,rows in groups.items():
        band,_,vv,vh,_=sources[key]
        channels=[np.load(path,mmap_mode="r",allow_pickle=False) for path in (vv,vh)]
        for start in range(0,len(rows),40):
            i,coord=map(np.asarray,zip(*rows[start:start+40]))
            first,second=(measure(a,b,coord,native,steer,broadband)
                          for a,b in zip(channels,geometry[key],strict=True))
            values[i]=(first+second)/2.
            beam[i]=band
    spans=np.cumsum([0,*[len(needed[k]) for k in scopes]])
    return {k:(values[ix[a:b]],beam[ix[a:b]])
            for k,a,b in zip(scopes,spans[:-1],spans[1:],strict=True)}


def pairing(engine,data,project,day,features,beam,cut):
    calls=engine.original(data,day,"full")
    ix=np.flatnonzero(calls[:,0]>=cut)
    origin=engine.audit.origin(data,day,calls)
    refs=engine.audit.references(project,data,day,origin)["full"]
    graph=engine.scene_for(calls,refs,origin)
    roles=np.full(len(calls),"unmatched",dtype="U18")
    for _,role,_,i in graph.mark(calls[ix]):
        roles[i]=role
    observed=np.isfinite(features).all(1)
    tags=roles[ix]
    pos=np.flatnonzero(observed&(tags=="tp"))
    neg=np.flatnonzero(observed&(tags=="explicit_nonship"))
    delta=abs(calls[ix[pos],0,None]-calls[ix[neg],0])
    valid=(beam[pos,None]==beam[neg][None])&(delta<=.5)
    a,b=linear_sum_assignment(np.where(valid,delta,1e4))
    chosen=valid[a,b]
    change=features[pos[a[chosen]],1:]-features[neg[b[chosen]],1:]
    return {"roles_on_shared_support":dict(Counter(tags[observed])),
            "matched_pairs":len(change),
            "ship_first":dict(zip(ARMS,(change>0).sum(0).tolist(),strict=True)),
            "nonship_first":dict(zip(ARMS,(change<0).sum(0).tolist(),strict=True)),
            "median_ship_minus_nonship":dict(zip(ARMS,np.median(change,axis=0).tolist(),strict=True)) if len(change) else None}


def run(data,project,out):
    probe=runpy.run_path(str(PUBLIC/"west_ocn_native_compare/chirp_probe.py"),run_name="joint_phase_source")
    ref=probe["ref"]
    native=probe["native"]
    old=ref["old"]["read_day"].__globals__
    accessory=runpy.run_path(str(PUBLIC/"rd_native_steering_filter/steering.py"),run_name="joint_contrast_source")
    broad=accessory["broadband_contrast"]
    saved={}
    def extract(_,day,needed):
        first=extract_day(day,needed,native,probe["steering_from_annotation"],broad)
        saved[day]=first
        return {s:x for s,(x,_) in first.items()}
    old["ARMS"]=ARMS
    old["raw_features"]=extract
    replay=runpy.run_path(str(PUBLIC/"rd_native_reference_censoring/censoring.py"),run_name="joint_fixed_replay")
    replay["run"].__globals__.update(ARMS=ARMS,load_runner=lambda:SimpleNamespace(**old))
    replay["run"](data,project,out)
    pairs={d:pairing(old["engine"],data,project,d,*saved[d]["full"],old["CUT"])
           for d in old["wind"]["LATE"]}
    qc={day:{k:int(np.isfinite(x).all(1).sum()) for k,(x,_) in scopes.items()}
        for day,scopes in saved.items()}
    old["engine"].save(out/"readout.json",{"known_pairs":pairs,"common_support":qc,
        "used_actual_vv_and_vh":True,"four_nonoverlapping_pulse_windows":True,
        "formal_confirmation_scored":False,"new_raw_cache_written":False})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    sys.path[:0]=[str(args.project/k) for k in ("tools_local","power_rd_projection","")]
    run(args.data,args.project,args.out)
