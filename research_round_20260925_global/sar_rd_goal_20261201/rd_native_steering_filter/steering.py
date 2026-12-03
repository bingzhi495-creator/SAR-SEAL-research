"""Apply registered TOPS phase choices to a fixed-candidate RD soft notch."""
import argparse
from collections import defaultdict
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
APERTURE = 256
HALF = APERTURE // 2
FREQ = np.fft.fftfreq(HALF)
TAPER = np.hanning(HALF)[None,None,:,None]
PHASOR = np.exp(2j*np.pi*FREQ)
CLOSE = np.arange(3,6)
FAR = np.array([0,1,2,6,7,8])
EPS = 1e-25
ARMS = ("current","linear_only","steering","steering_reverse")


def phase_charges(lag, frequency, rate, steering_rate):
    t = lag[...,None]
    linear = t * frequency[:,None,:]
    geometric = .5 * rate[:,None,:] * t**2
    steering = .5 * steering_rate * t**2
    return linear+geometric, linear, linear+steering, linear-steering


def wrap_cycles(delta):
    return (delta+.5)%1.-.5


def broadband_contrast(samples):
    energy = np.sum(np.abs(samples.reshape(-1,2,HALF,9)*TAPER)**2,axis=2)
    center = energy[...,CLOSE].mean(-1)
    guard = np.median(energy[...,FAR],axis=-1)
    return np.log10((center+EPS)/(guard+EPS)).min(-1)


def spectral_contrast(samples):
    power = np.abs(np.fft.fft(samples.reshape(-1,2,HALF,9)*TAPER,axis=2))**2
    guard = power[...,FAR]
    share = guard/np.maximum(guard.sum(axis=2,keepdims=True),EPS)
    guard_center = np.angle(np.median(share,axis=-1)@PHASOR)/(2*np.pi)
    distance = wrap_cycles(FREQ[None,None,:]-guard_center[:,::-1,None])
    weights = 1.-.75*np.exp(-.5*(distance*32.)**2)
    center = power[...,CLOSE].mean(-1)
    background = np.median(guard,axis=-1)
    filtered = (np.sum(weights*center,axis=-1)+EPS)/(np.sum(weights*background,axis=-1)+EPS)
    return np.log10(filtered).min(-1), wrap_cycles(guard_center[:,1]-guard_center[:,0])


def measure(raw, radar, coordinates, native, steering_from_annotation):
    # Match chirp_probe.py's physical range interpolation and phase reference.
    center,row,col = coordinates.T
    ranges = col[:,None] + native.TAPS
    times = center.astype(int)[:,None] + np.arange(-HALF,HALF)
    bins,_,_ = native.radar.phase_coordinates(radar,times[:,:,None],row[:,None,None],ranges[:,None,:])
    good = np.all((bins>=0)&(bins<511),axis=(1,2))
    good &= (times[:,0]>=0)&(times[:,-1]<len(raw))
    geo,prf,_,wave,*_ = radar
    good &= np.all(geo.valid(geo.pulse(row)[:,None],ranges),axis=1)
    values = np.full((len(good),len(ARMS)+1),np.nan)
    difference = np.full((len(good),len(ARMS)),np.nan)
    if not good.any():
        return values,difference,good
    times = times[good]
    selected = bins[good]
    idx = selected.astype(int)
    fraction = selected - idx
    samples = (1.-fraction)*raw[times[:,:,None],idx] + fraction*raw[times[:,:,None],idx+1]
    midpoint = center[good]-.5
    _,frequency,rate = native.radar.phase_coordinates(radar,midpoint[:,None],row[good,None],ranges[good])
    steering_rate = steering_from_annotation(geo.safe_path,wave)/prf**2
    phases = phase_charges(times-midpoint[:,None],frequency,rate,steering_rate)
    values[good,0] = broadband_contrast(samples)
    for j,cycles in enumerate(phases):
        demodulated = samples*np.exp(-2j*np.pi*cycles)
        values[good,j+1], delta = spectral_contrast(demodulated)
        difference[good,j] = prf*np.abs(delta)
    return values,difference,good


def rollup_features(data, day, needed, native, steering_from_annotation, qc, vv_only):
    scopes = tuple(needed)
    flat = np.vstack([needed[s] for s in scopes]).astype(int)
    unique,inverse = np.unique(flat,axis=0,return_inverse=True)
    files,_ = native.radar.raw_paths(day)
    assignments,geometry = native.choose_crops(day,unique,files)
    grouped = defaultdict(list)
    for i,(key,coords,_) in assignments.items():
        grouped[key].append((i,coords))
    features = np.full((len(unique),len(ARMS)+1),np.nan)
    guard = np.full((len(unique),2,len(ARMS)),np.nan)
    for key,rows in grouped.items():
        _,_,vv,vh,_ = files[key]
        channels = [np.load(path,mmap_mode="r",allow_pickle=False) for path in (vv,vh)]
        for start in range(0,len(rows),32):
            ids,coords = map(np.asarray,zip(*rows[start:start+32]))
            observed = [measure(raw,sensor,coords,native,steering_from_annotation)
                        for raw,sensor in zip(channels,geometry[key],strict=True)]
            accepted = observed[0][2]&observed[1][2]
            values = observed[0][0][accepted]
            if not vv_only:
                values = .5*(values+observed[1][0][accepted])
            features[ids[accepted]] = values
            guard[ids[accepted]] = np.stack((observed[0][1][accepted],observed[1][1][accepted]),axis=1)
    spans = np.cumsum([0]+[len(needed[s]) for s in scopes])
    qc[day] = {}
    results = {}
    for scope,start,stop in zip(scopes,spans[:-1],spans[1:],strict=True):
        results[scope] = features[inverse[start:stop]]
        residual = guard[inverse[start:stop]]
        valid = np.isfinite(residual).all(axis=(1,2))
        qc[day][scope] = {"common_dual_pol_support":int(valid.sum()),
          "guard_absolute_halves_difference_hz_q10_q50_q90":{
              band:{arm:np.quantile(residual[valid,k,j],[.1,.5,.9]).tolist()
                    for j,arm in enumerate(ARMS)} if valid.any() else None
              for k,band in enumerate(("VV","VH"))}}
    print(day,{scope:x["common_dual_pol_support"] for scope,x in qc[day].items()},flush=True)
    return results


def run(data, project, output, vv_only=False):
    probe = runpy.run_path(str(PUBLIC/"west_ocn_native_compare/chirp_probe.py"),run_name="independent_steering_probe")
    parent = probe["ref"]["old"]["read_day"].__globals__
    native = probe["native"]
    np.testing.assert_array_equal(CLOSE,native.CLOSE)
    np.testing.assert_array_equal(FAR,native.FAR)
    qc = {}

    def extract(data,day,needed):
        return rollup_features(data,day,needed,native,probe["steering_from_annotation"],qc,vv_only)

    # Bind the original engine once to preserve common support, matches and workpoints.
    parent["ARMS"] = ARMS
    parent["raw_features"] = extract
    prior = runpy.run_path(str(PUBLIC/"rd_native_reference_censoring/censoring.py"),run_name="common_calibration_replay")
    scoring = prior["run"].__globals__
    scoring["ARMS"] = ARMS
    scoring["load_runner"] = lambda: SimpleNamespace(**parent)
    prior["run"](data,project,output)
    parent["engine"].save(output/"measurement_qc.json",{"aperture":APERTURE,
        "by_day":qc,"new_raw_cache_written":False,"formal_confirmation_scored":False})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("project",type=Path)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--vv-only",action="store_true")
    args=parser.parse_args()
    sys.path[:0] = [str(args.project/name) for name in ("tools_local","power_rd_projection","")]
    if args.vv_only and args.out == HERE:
        parser.error("--vv-only requires a separate --out directory")
    run(args.data,args.project,args.out,args.vv_only)
