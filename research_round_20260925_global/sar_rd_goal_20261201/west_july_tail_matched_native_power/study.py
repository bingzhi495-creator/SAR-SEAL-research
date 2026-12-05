"""Paired native power measurements on exact recorded July proposal-tail positions."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.fft import fft, fftshift

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PARENT = PUBLIC/"west_july_polar_tail_support"
spec = spec_from_file_location("july_tail_power_parent",PARENT/"study.py")
tail = module_from_spec(spec)
spec.loader.exec_module(tail)
import vh_reader as reader

FFT = 128
SHIFTS = np.arange(-1,2)
BINS = np.array([-8,-7,-6,6,7,8])
WRONG_FREQ = 32
WRONG_RANGE = 4
METRICS = ("center_cell_same_frequency", "center_3x3_same_frequency",
           "center_3x3_shifted_background_frequency", "shifted_range_3x3_same_frequency")
MECHANISMS = {"pooling_increment":0,"same_frequency_increment":2,"centered_range_increment":3}


def signal_valid(rows):
    return np.isfinite(rows).all(axis=(1,2)) & np.any(rows[:,1:-1,:]!=0,axis=(1,2))


def spectral_power(samples):
    mid = samples.shape[2]//2
    x = samples[:,:,mid-8:mid+9].astype(np.complex128)
    tapered = x*np.hanning(x.shape[1])[None,:,None]
    return np.abs(fftshift(fft(tapered,n=FFT,axis=1,norm="ortho"),axes=1))**2


def select_frequency(power):
    return power[:,:,7:10].mean(axis=2).argmax(axis=1)


def features(power,anchor):
    r = np.arange(len(power))[:,None,None]
    ff = (anchor[:,None]+SHIFTS[None,:])%FFT
    common = np.quantile(power[r,ff[:,:,None],(8+BINS)[None,None,:]],.75,axis=(1,2))
    wrong = np.quantile(power[r,(ff[:,:,None]+WRONG_FREQ)%FFT,(8+BINS)[None,None,:]],.75,axis=(1,2))
    central = power[r,ff[:,:,None],(8+SHIFTS)[None,None,:]].mean(axis=(1,2))
    displaced = power[r,ff[:,:,None],(8+WRONG_RANGE+SHIFTS)[None,None,:]].mean(axis=(1,2))
    single = power[np.arange(len(power)),anchor,8]
    target = np.column_stack((single,central,central,displaced))
    guard = np.column_stack((common,common,wrong,common))
    floor = power.mean(axis=(1,2))[:,None]*1e-12
    if not np.all(floor>0):
        raise ValueError("Nonzero crop must have positive mean FFT power")
    clipped = ((target<floor)|(guard<floor)).any(axis=1)
    ratio = np.maximum(target,floor)/np.maximum(guard,floor)
    return np.column_stack((10*np.log10(ratio),clipped))


def pack_view(samples):
    """Pack statistics, retaining the production reader's crop selection."""
    valid = signal_valid(samples)
    out = np.full(samples.shape,np.nan,dtype=np.float32)
    if valid.any():
        flat = out.reshape(len(out),-1)
        selected = np.flatnonzero(valid)
        flat[selected,0] = 1.
        accepted = samples[valid]
        if samples.shape[1]==64:
            power = spectral_power(accepted)
            flat[selected,1:6] = features(power,select_frequency(power))
        else:
            nested = accepted[:,32:96,8:25]
            usable = signal_valid(nested)
            if usable.any():
                short = spectral_power(nested[usable])
                long = spectral_power(accepted[usable])
                k = select_frequency(short)
                flat[selected[usable],1:6] = features(short,k)
                flat[selected[usable],6:11] = features(long,k)
    return out,valid


def synthetic_check():
    power = np.ones((1,FFT,17))
    k = np.array([20])
    power[0,19:22,7:10] = 9
    power[0,20,8] = 13
    power[0,51:54,(8+BINS)] = 4
    values = features(power,k)[0]
    mean = (8*9+13)/9
    np.testing.assert_allclose(values[:4],10*np.log10([13,mean,mean/4,1]))
    np.testing.assert_allclose(features(power*5,k),values[None,:])
    assert values[4]==0
    x = np.ones((2,128,33),np.complex64)
    payload,valid = pack_view(x)
    assert valid.all()
    assert np.isfinite(payload.reshape(2,-1)[:,:11]).all()


def read_pairs(r,project,data,day,pack,previous,expected):
    original = tail.controls
    captured = {}

    def copy_pairs(pool,roles,pivots,old):
        matched = original(pool,roles,pivots,old)
        arm = tail.ARMS[len(captured)]
        captured[arm] = pool[np.array(matched["unmatched"],dtype=int),1:].astype(int)
        return matched

    with patch.object(tail,"controls",copy_pairs):
        reproduced = tail.summarize_day(r,project,data,day,pack,previous)
    if reproduced!=expected:
        raise ValueError("Published July tail powers must use the exact rank and support receipts")
    return captured


def statistics(changes):
    return dict(pairs=len(changes),positive=int((changes>0).sum()),negative=int((changes<0).sum()),
                ties=int((changes==0).sum()),median_db=float(np.median(changes)) if len(changes) else None)


def summarize(metrics):
    difference = metrics[:,0,:4]-metrics[:,1,:4]
    return dict(pairs=len(metrics),
                contrasts={m:statistics(difference[:,k]) for k,m in enumerate(METRICS)},
                mechanism_increments={m:statistics(difference[:,1]-difference[:,k])
                                      for m,k in MECHANISMS.items()},
                floor_uses=int(metrics[:,:,4].sum()))


def run(project,data):
    synthetic_check()
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/x) for x in ("tools_local","power_rd_projection","local_rd_input","")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    base_lock = tail.base.read(tail.PARENT/"lock.json")
    primary = tail.base.read(tail.PARENT/"results.json")
    expected = tail.base.read(PARENT/"results.json")
    cohorts = {k:{"short":[],"nested_short":[],"long":[]} for k in tail.ARMS}
    supports = {}
    for day in tail.base.DAYS:
        pack = tail.base.prepare(r,project,data,day,base_lock["original_cutoffs"]["raw_high"])
        if json.loads(json.dumps(pack[-1]))!=base_lock["by_day"][day]:
            raise ValueError("Changed independent source proposal admission")
        pairs = read_pairs(r,project,data,day,pack,primary["by_date"][day],expected["by_day"][day])
        xy = np.unique(np.vstack([p.reshape(-1,2) for p in pairs.values()]),axis=0)
        lookup = {tuple(p):k for k,p in enumerate(xy)}
        with patch.object(reader,"rd_window",pack_view):
            short = reader.measure(r,project,data,day,xy,pulses=64,columns=17)
            long = reader.measure(r,project,data,day,xy,pulses=128,columns=33)
        short = short.reshape(len(xy),-1)[:,:6]
        long = long.reshape(len(xy),-1)[:,:11]
        supports[day] = dict(unique_centers=len(xy),by_arm={})
        for arm,group in pairs.items():
            ix = np.array([[lookup[tuple(p)] for p in pair] for pair in group],dtype=int)
            spec = expected["by_day"][day]["arms"][arm]["matched_control"]["unmatched"]
            window_s = np.isfinite(short[ix,0])
            window_l = np.isfinite(long[ix,0])
            if not np.array_equal(window_s.sum(axis=0),[spec["paired_gain_rows_windows"]["short"],spec["windows"]["short"]]):
                raise ValueError("Short-window coverage differs from the matched source")
            if not np.array_equal(window_l.sum(axis=0),[spec["paired_gain_rows_windows"]["long"],spec["windows"]["long"]]):
                raise ValueError("Long-window coverage differs from the matched source")
            complete_short = np.isfinite(short[ix,1:6]).all(axis=(1,2))
            complete_long = np.isfinite(long[ix,1:11]).all(axis=(1,2))
            supports[day]["by_arm"][arm] = dict(fixed_pairs=len(ix),compatible_short_pairs=int(complete_short.sum()),
                                               compatible_nested_length_pairs=int(complete_long.sum()))
            cohorts[arm]["short"].append(short[ix[complete_short],1:6])
            cohorts[arm]["nested_short"].append(long[ix[complete_long],1:6])
            cohorts[arm]["long"].append(long[ix[complete_long],6:11])
    report = {}
    for arm,parts in cohorts.items():
        arrays = {key:np.vstack(x) for key,x in parts.items()}
        report[arm] = {key:summarize(values) for key,values in arrays.items()}
        longer = arrays["long"][:,:,:4]-arrays["nested_short"][:,:,:4]
        improvement = longer[:,0]-longer[:,1]
        report[arm]["length_increment_in_pair_contrast"] = {
            m:statistics(improvement[:,k]) for k,m in enumerate(METRICS)
        }
        print(arm,report[arm],flush=True)
    return dict(protocol_sha256=tail.base.sha(HERE/"PROTOCOL_ZH.md"),
                upstream_tail_sha256=tail.base.sha(PARENT/"results.json"),
                supports=supports,results=report,explicit_nonship_pairs=0,
                no_additional_score_or_training=True,formal_confirmation_scored=False)


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("project",type=Path)
    cmd.add_argument("data",type=Path)
    cmd.add_argument("--verify",action="store_true")
    args = cmd.parse_args()
    destination = HERE/"results.json"
    if destination.exists()!=args.verify:
        raise ValueError("Use --verify to reproduce the original measured result")
    body = (json.dumps(run(args.project,args.data),sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    if args.verify:
        if destination.read_bytes()!=body:
            raise ValueError("Independent paired read differs")
        tail.base.write(HERE/"verification.json",dict(byte_exact={"results.json":sha256(body).hexdigest()},
                                                      formal_confirmation_scored=False))
    else:
        destination.write_bytes(body)


if __name__=="__main__":
    main()
