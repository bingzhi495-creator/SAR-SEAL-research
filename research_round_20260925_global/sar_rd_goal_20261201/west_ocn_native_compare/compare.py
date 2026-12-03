"""Compare a same-pass ocean reference with physical candidate spectra on common support."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
old=runpy.run_path(str(HERE.parent/"rd_native_spectral_filter/rd_filter.py"),run_name="rd_native_base")
native=old["native"]
engine=old["engine"]
CUT=old["CUT"]
CENTER,GUARD=native.CLOSE,native.FAR
DAY="20200824"
FREQ=np.fft.fftfreq(128)
REFS=("east","north","west","south")


def readout(traces):
    half=traces.shape[2]//2
    signal=traces[:,0].reshape(-1,2,half,9)
    power=abs(np.fft.fft(signal*np.hanning(half)[None,None,:,None],n=128,axis=2))**2
    guard=power[...,GUARD]
    share=guard/np.maximum(guard.sum(2,keepdims=True),1e-25)
    spectrum=np.median(share,axis=-1)
    center=power[...,CENTER].mean(-1)
    return np.stack((center,spectrum,np.median(guard,axis=-1)),axis=2)


def native_observations(calls,pulses=64):
    sites=calls[:,1:].astype(int)
    files,_=native.radar.raw_paths(DAY)
    assignment,sensors=native.choose_crops(DAY,sites,files)
    groups=defaultdict(list)
    for i,(key,coord,_) in assignment.items():
        groups[key].append((i,coord))
    saved=np.full((len(sites),2,3,128),np.nan)
    prf,wave,beam=[np.full(len(sites),np.nan) for _ in range(3)]
    nominal=np.zeros(len(sites),bool)
    width_index=native.radar.WIDTHS.index(pulses)
    for key,rows in groups.items():
        band,_,vv,_,_=files[key]
        radar=sensors[key][0]
        source=np.load(vv,mmap_mode="r",allow_pickle=False)
        for i in range(0,len(rows),48):
            ids,coords=map(np.asarray,zip(*rows[i:i+48]))
            y,ok=native.tracks(source,radar,coords,np.zeros(len(ids),int),
                               readout=readout,readout_shape=(2,3,128),pulse_count=pulses)
            ctr,row,col=coords.T
            _,illuminated=native.radar.window_support((radar,),ctr,row,col,len(source))
            nominal[ids]=illuminated[:,width_index]&ok
            keep=ids[ok]
            saved[keep]=y[ok]
            prf[keep],wave[keep],beam[keep]=float(radar[1]),float(radar[3]),band
    return saved,prf,wave,beam,nominal


def wrap(hz,prf):
    return (hz+prf/2)%prf-prf/2


def quantile(x):
    q=np.asarray(x)
    q=q[np.isfinite(q)]
    return np.quantile(q,[.1,.5,.9]).tolist() if len(q) else None


def center_read(p,prf):
    ph=np.exp(2j*np.pi*FREQ)
    q=(p*ph).sum(-1)/np.maximum(p.sum(-1),1e-25)
    both=q.mean(1)
    return (np.angle(both)*prf/(2*np.pi), abs(both),
            abs(wrap(np.angle(q[:,0]*q[:,1].conj())*prf/(2*np.pi),prf)))


def relative_validation(errors,beam,blocks,cell):
    # For aggregate alignment, select one row for each actual OCN estimate.
    _, unique=np.unique(cell,return_index=True)
    err,b,p=errors[unique],beam[unique],blocks[unique]
    chosen=np.full_like(err,np.nan)
    for block in range(int(p.max())+1):
        test=p==block
        if not test.any():
            continue
        for beam_id in np.unique(b[test]):
            train=(b==beam_id)&~test
            if train.sum()>=3:
                where=test&(b==beam_id)
                chosen[where]=err[where]-np.median(err[train],axis=0)
    return chosen


def product_relations(field,wave):
    obs,geo,miss=(field[k][:,0] for k in ("rvlDcObs","rvlDcGeo","rvlDcMiss"))
    target=2*field["rvlRadVel"][:,0]/wave
    inc=np.deg2rad(field["rvlIncidenceAngle"][:,0])
    options={"velocity_los":target,"velocity_with_incidence":target*np.sin(inc)}
    counterparts={"observed":obs,"obs_minus_geo":obs-geo,
                  "obs_minus_geo_minus_miss":obs-geo-miss,"obs_minus_geo_plus_miss":obs-geo+miss}
    return {v:{k:{str(s):quantile(abs(y-s*x)) for s in (-1,1)} for k,y in counterparts.items()}
            for v,x in options.items()}


def score_filtered(power,centers,prf):
    delta=wrap(FREQ[None,None,:]*prf[:,None,None]-centers[:,:,None],prf[:,None,None])
    weights=1-.75*np.exp(-.5*(delta/(prf[:,None,None]/32))**2)
    numerator=np.einsum("baf,bhf->bah",weights,power[:,:,0])
    denominator=np.einsum("baf,bhf->bah",weights,power[:,:,2])
    raw=power[:,:,0].sum(-1)/np.maximum(power[:,:,2].sum(-1),1e-25)
    score=np.log10(np.maximum(numerator/np.maximum(denominator,1e-25),1e-25)).min(-1)
    return np.column_stack((np.log10(np.maximum(raw,1e-25)).min(-1),score))


def pair_summary(calls,beam,roles,values,names):
    yes=np.flatnonzero(roles=="tp")
    no=np.flatnonzero(roles=="explicit_nonship")
    if not len(yes) or not len(no):
        return {"pairs":0,"roles":dict(Counter(roles))}
    delta=abs(calls[yes,0,None]-calls[no,0][None])
    possible=(delta<=.5)&(beam[yes,None]==beam[no][None])
    ii,jj=linear_sum_assignment(np.where(possible,delta,1e3))
    good=possible[ii,jj]
    idx,jdx=yes[ii[good]],no[jj[good]]
    gain=values[idx]-values[jdx]
    return {"pairs":len(idx),"roles":dict(Counter(roles)),
            "ship_ahead":dict(zip(names,(gain>0).sum(0).tolist(),strict=True)),
            "positive_ties":dict(zip(names,(gain==0).sum(0).tolist(),strict=True)),
            "median_ship_minus_nonship":dict(zip(names,[quantile(g)[1] if len(g) else None for g in gain.T],strict=True))}


def main(data,project,scratch,out):
    original=engine.original(data,DAY,"full")
    high=original[original[:,0]>=CUT]
    with np.load(scratch,allow_pickle=False) as f:
        assert str(f["candidate_digest"])==sha256(high.tobytes()).hexdigest()
        field={k:f[k] for k in f.files}
    print("Measuring original VV guard-band spectra",flush=True)
    native_power,prf,wave,beam,_=native_observations(high)
    has=np.isfinite(prf)
    joint=has&field["ready"].all(1)&np.all(field["grid_index"][:,:1]!=field["grid_index"][:,1:],axis=1)
    idx=np.flatnonzero(joint)
    assert len(idx)>0 and np.isfinite(wave[idx]).all()
    subset={k:v[idx] for k,v in field.items() if v.ndim==2 and len(v)==len(high)}
    hz,coherence,between=center_read(native_power[idx,:,1],prf[idx])
    corrected=2*subset["rvlRadVel"]/wave[idx,None]
    names=("zero","same_positive","same_negative",*REFS,*(k+"_negative" for k in REFS))
    tails=np.column_stack((np.zeros(len(idx)),corrected[:,0],-corrected[:,0],corrected[:,1:],-corrected[:,1:]))
    error=wrap(hz[:,None]-tails,prf[idx,None])
    _,cells=np.unique(subset["grid_index"][:,0],return_index=True)
    _,blocks=np.unique(high[idx,1:].astype(int)//512,axis=0,return_inverse=True)
    adjusted=relative_validation(error,beam[idx],blocks,subset["grid_index"][:,0])
    observation={
      "ready_origin_center_full":int(field["ready"][:,0].sum()),"native_candidate_count":int(has.sum()),
      "common_before_groups":len(idx),"common_unique_ocean_cells":len(cells),
      "common_spatial_blocks":len(np.unique(blocks)),
      "leave_block_out_cells":int(np.isfinite(adjusted[:,0]).sum()),
      "median_bounds_hz":{k:quantile(v) for k,v in {"native_prf":prf[idx],
        "nominal_64_pulse_bin":prf[idx]/64,"native_center":hz,"half_difference":between,
        "ocn_to_RVLF":corrected[:,0],
        "ocn_reported_radial_std_to_hz":2*subset["rvlRadVelStd"][:,0]/wave[idx]}.items()},
      "guard_spectrum_resultant":quantile(coherence),
      "product_relationships_abs_residual_hz_on_unique_cells":product_relations({k:v[cells] for k,v in subset.items()},wave[idx][cells]),
      "uncentered_abs_error_on_unique_cells":dict(zip(names,[quantile(abs(e[cells])) for e in error.T],strict=True)),
      "leave_block_out_abs_error":dict(zip(names,[quantile(abs(e)) for e in adjusted.T],strict=True))
    }
    # All signs, bands and controls are fixed before opening the development identity map.
    origin=engine.audit.origin(data,DAY,original)
    graph=engine.scene_for(original,engine.audit.references(project,data,DAY,origin)["full"],origin)
    observed=np.full(len(original),"unmatched",dtype="U18")
    for _,role,_,location in graph.mark(high):
        observed[location]=role
    roles=observed[original[:,0]>=CUT][idx]
    values=score_filtered(native_power[idx],tails,prf[idx])
    pairs=pair_summary(high[idx],beam[idx],roles,values,("unfiltered",*names))
    payload={"source":json.loads(str(field["receipt"])),"fixed_control_order":list(names),
      "comparison":observation,"candidate_pairs":pairs,"day":DAY,
      "detector_cut_changed":False,"distinct_independent_scenes":1,"formal_confirmation_scored":False}
    engine.save(out,payload)


def native_check(data,project,out):
    calls=engine.original(data,DAY,"full")
    high=calls[:,0]>=CUT
    power,prf,wave,beam,_=native_observations(calls[high])
    actual=np.isfinite(prf)
    y=power[actual]
    prf=prf[actual]
    hz,strength,disagreement=center_read(y[:,:,1],prf)
    opposite=y[:,::-1,1]
    phase=np.angle((opposite*np.exp(2j*np.pi*FREQ)).sum(-1))
    over=(phase*prf[:,None])/(2*np.pi)
    native_delta=wrap(FREQ[None,None,:]*prf[:,None,None]-over[:,:,None],prf[:,None,None])
    weights=1-.75*np.exp(-.5*(native_delta/(prf[:,None,None]/32))**2)
    cross_half=np.log10(np.maximum(np.sum(y[:,:,0]*weights,-1)/
                                  np.maximum(np.sum(y[:,:,2]*weights,-1),1e-25),1e-25)).min(-1)
    s=np.column_stack((np.zeros(len(y)),np.full(len(y),34),np.full(len(y),-34)))
    filtered=score_filtered(y,s,prf)
    # Compare two declared constant-frequency perturbations, not synthetic ocean fields.
    support={"ready_vv":int(actual.sum()),"original_high":int(high.sum()),"median_bounds_hz":{
        "prf":quantile(prf),"width_from_32_actual_pulses":quantile(prf/32),
        "native_guard_center":quantile(hz),"absolute_difference_between_halves":quantile(disagreement)},
        "half_agreement_within_10_25_50_hz":[int((disagreement<=v).sum()) for v in (10,25,50)],
        "guard_spectrum_resultant":quantile(strength),
        "magnitude_change_from_zero_center":[quantile(abs(filtered[:,j]-filtered[:,1])) for j in (2,3)],
        "native_neighbor_center_fold_min_score_change":quantile(cross_half-filtered[:,1])}
    origin=engine.audit.origin(data,DAY,calls)
    graph=engine.scene_for(calls,engine.audit.references(project,data,DAY,origin)["full"],origin)
    role=np.full(len(calls),"unmatched",dtype="U18")
    for _,tag,_,i in graph.mark(calls[high]):
        role[i]=tag
    pairs=pair_summary(calls[high][actual],beam[actual],role[high][actual],
                       np.column_stack((filtered,cross_half)),
                       ("unfiltered","zero","constant_positive_34_hz","constant_negative_34_hz","guard_cross_half"))
    engine.save(out,{"support":support,"pairs":pairs,"day":DAY,"ocean_pairing_applied":False,
                     "native_only":True,"formal_confirmation_scored":False})

def windows_check(data,out):
    marks=engine.original(data,DAY,"full")
    high=marks[marks[:,0]>=CUT]
    widths=(64,128,256)
    observations={}
    for length in widths:
        values,prf,_,_,nominal=native_observations(high,pulses=length)
        ready=np.isfinite(prf)
        readings=np.full((len(high),3),np.nan)
        readings[ready]=np.column_stack(center_read(values[ready,:,1],prf[ready]))
        observations[length]=(readings,ready,nominal)
    common=np.logical_and.reduce([v[1] for v in observations.values()])
    nominal=np.logical_and.reduce([v[2] for v in observations.values()])
    scopes={}
    for name,use in (("common_measured",common),("common_nominal",nominal)):
        scopes[name]={}
        for k,(x,_,_) in observations.items():
            freq,shape,delta=x[use].T
            scopes[name][str(k)]={"sites":len(x[use]),"median_bounds_center_hz":quantile(freq),
                "median_bounds_disagreement_hz":quantile(delta),
                "median_bounds_guard_resultant":quantile(shape),
                "agree_within_10_25_50_hz":[int((delta<=h).sum()) for h in (10,25,50)]}
    engine.save(out,{"day":DAY,"original_high":len(high),"by_window_support":
      {str(k):{"ready":int(v[1].sum()),"nominal":int(v[2].sum())} for k,v in observations.items()},
      "common_across_widths":scopes,"raw_window_phase_model_held_fixed":True,
      "ocean_fields_applied":False,"vessel_labels_read":False,"formal_confirmation_scored":False})

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--scratch",type=Path)
    choice.add_argument("--native-only",action="store_true")
    choice.add_argument("--windows",action="store_true")
    parser.add_argument("--output",type=Path,default=HERE/"results.json")
    a=parser.parse_args()
    if a.windows:
        windows_check(a.data,a.output)
    elif a.native_only:
        native_check(a.data,a.project,a.output)
    else:
        main(a.data,a.project,a.scratch,a.output)
