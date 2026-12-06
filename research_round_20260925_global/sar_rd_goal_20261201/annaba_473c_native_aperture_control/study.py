"""Compare normalized same-pulse coherent and block-power combinations at known fixed sites."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import runpy

import numpy as np
from scipy.signal import fftconvolve
from zstandard import ZstdDecompressor

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "annaba_473c_native_jetty_controls"
RAW = runpy.run_path(str(PARENT / "study.py"))
FILES = ("lock.json", "results.json")
CAP = 48 << 20
LENGTHS = (64,128,256)
FREQUENCY_SPACING_RATIO = (1.,.25)
HALF_WIDTH = 8
FREQUENCY_CENTERS = (0,-8,8)
FREQUENCY_ARMS = ("local_max","west_doppler_control","east_doppler_control")
METHODS = ("full_coherent","split_64_power_mean")


def read(path):
    return json.loads(path.read_bytes())


def spectral_power(grid, phase, units):
    pulses = phase.shape[-2]
    seq = np.arange(pulses)
    taper = np.hanning(pulses)
    tones = np.exp(-2j*np.pi*seq[:,None]*units[None,:]/64)
    weighted = grid*phase
    full = np.einsum("...nr,nm->...rm",weighted,taper[:,None]*tones,optimize=True)
    block_taper = np.hanning(64)
    sub = weighted.reshape(*weighted.shape[:-2],pulses//64,64,weighted.shape[-1])
    block = np.einsum("...bnr,bnm->...brm",sub,
                      (tones*block_taper[seq%64,None]).reshape(pulses//64,64,-1),
                      optimize=True)
    return abs(full)**2/np.sum(taper**2), np.mean(abs(block)**2,axis=-3)/np.sum(block_taper**2)


class FixedWindowCenters:
    """Use the parent discovery and replace its regular aperture-start selector."""
    def __init__(self, fixed):
        self.fixed = np.array(fixed)
        self.selected = False

    def __getattr__(self, key):
        return getattr(np,key)

    def rint(self, values):
        if values.ndim == 1 and values.shape == self.fixed.shape:
            if self.selected or not np.allclose(values/values[1], [.5,1.,1.5]):
                raise ValueError("Parent aperture-start selection contract changed")
            self.selected = True
            return self.fixed.copy()
        return np.rint(values)


def prepare():
    base = read(PARENT/"lock.json")
    start = np.asarray(base["window_starts"]) - (max(LENGTHS)-64)//2
    adapter = FixedWindowCenters(start)
    fn = RAW["load_window"]
    scope = fn.__globals__
    with patch.dict(scope, PULSES=max(LENGTHS), HEIGHTS=(35,), CAP=CAP, np=adapter):
        lock, design = fn(RAW["locations"]())
    if not adapter.selected or lock["window_starts"] != start.tolist():
        raise ValueError("Nested windows were not aligned to the original centers")
    expected = ("raw_group","official_group","cmr_receipt","grd_production_receipts",
                "native_packet_receipt","range_sampling_hz")
    if any(lock[k] != base[k] for k in expected):
        raise ValueError("Raw clock or same-pass product changed")
    # Record the registered base frequency units separately from the 256-pulse bin.
    lock.update(protocol_sha256=RAW["digest"](HERE/"PROTOCOL_ZH.md"),
                code_sha256=RAW["digest"](Path(__file__)),
                parent_lock_sha256=RAW["digest"](PARENT/"lock.json"),
                parent_results_sha256=RAW["digest"](PARENT/"results.json"),
                prior_64_starts=base["window_starts"], original_doppler_grid_spacing_hz=base["doppler_bin_hz"],
                lengths=LENGTHS, grid_spacing_in_original_bin_units=FREQUENCY_SPACING_RATIO,
                common_range_half_width_lags=HALF_WIDTH, common_frequency_centers_original_bins=FREQUENCY_CENTERS,
                max_compressed_echo_bytes=CAP)
    return lock,design


def acquire(window):
    remote, cy, cx, cols, starts, _, jobs, keys, h, fs, carrier, rho, lag, chirp_len = window

    def get(key):
        y,x=key
        body,rs=RAW["SOURCE"]["read"](remote+f"echo/c/{y}/{x}",RAW["PER_CHUNK"],class_="echo")
        data=ZstdDecompressor().decompress(body,max_output_size=8*cy*cx)
        return key,np.frombuffer(data,dtype="<c8").reshape(cy,-1)[:,:min(cx,cols-x*cx)],rs

    with ThreadPoolExecutor(max_workers=8) as pool:
        fetched = list(pool.map(get,keys))
    raw = {k:v for k,v,_ in fetched}
    if not all(np.isfinite(v).all() for v in raw.values()):
        raise ValueError("Public source contains unavailable samples")
    t=np.arange(chirp_len)/fs
    tx=np.exp(2j*np.pi*(h["tx_pulse_start_freq"]*t+.5*h["tx_ramp_rate"]*t*t))/np.sqrt(chirp_len)
    values, qa=[],[]
    seq=np.arange(max(LENGTHS))
    for i,(start,(rr,cc)) in enumerate(zip(starts,jobs,strict=True)):
        slab=np.vstack([np.hstack([raw[y,x] for x in cc]) for y in rr])
        start -= rr[0]*cy
        iq=slab[start:start+len(seq)].astype(np.complex128)
        rc=fftconvolve(iq,tx[None,::-1].conj(),mode="valid",axes=1)
        for p,k in ((0,0),(128,rc.shape[1]//2),(255,rc.shape[1]-1)):
            ref=np.vdot(tx,iq[p,k:k+chirp_len])
            qa.append(float(abs(ref-rc[p,k])/np.max(abs(rc[p]))))
        indices=lag[:,i,0,:,:,None]-cc[0]*cx+np.arange(-HALF_WIDTH,HALF_WIDTH+1)
        grid=rc[seq[None,None,:,None],indices]
        range_path=rho[:,i,0]
        phase=np.exp(4j*np.pi*carrier/RAW["C"]*(range_path-range_path.mean(-1,keepdims=True)))[...,None]
        values.append((grid,phase))
    if max(qa)>1e-10:
        raise ValueError("Range compression differed from direct correlation")
    return values,[rs for _,_,rs in fetched],max(qa)


def summaries(values):
    output={}
    for pulses in LENGTHS:
        slices=slice((256-pulses)//2,(256+pulses)//2)
        by_grid={}
        for name, width in zip(("coarse","fine"),FREQUENCY_SPACING_RATIO,strict=True):
            offsets=np.arange(-1,1+width/2,width)
            units=(np.asarray(FREQUENCY_CENTERS)[:,None]+offsets).ravel()
            stages=np.asarray([spectral_power(x[...,slices,:],phase[...,slices,:],units)
                               for x,phase in values])
            peaks=stages.reshape(*stages.shape[:-1],len(FREQUENCY_ARMS),len(offsets)).max(axis=(-3,-1))
            by_grid[name]={method:{band:[RAW["contrast"](peaks[:,m,clock,:,f]) for clock in range(2)]
                                  for f,band in enumerate(FREQUENCY_ARMS)}
                           for m,method in enumerate(METHODS)}
        output[str(pulses)]=by_grid
    return output


def compare_prior(output):
    before=read(PARENT/"results.json")["by_clock_each_early_mid_late"]
    current=output["64"]["coarse"]["full_coherent"]
    for k in FREQUENCY_ARMS:
        for original,test in zip(before[k],current[k],strict=True):
            if original["target_beats_water_max"] != test["target_beats_water_max"]:
                raise ValueError("Parent 64-pulse roles changed: " + k)
            np.testing.assert_allclose(original["target_minus_water_median_dB"],
                                       test["target_minus_water_median_dB"],rtol=0.,atol=.00011)


def run(dest):
    lock, window=prepare()
    ahead=RAW["save"](dest,"lock.json",lock)
    print("Locked three windows per length", lock["lengths"], "compressed objects",lock["num_objects"],flush=True)
    data,receipts,qa=acquire(window)
    output=summaries(data)
    compare_prior(output)
    RAW["save"](dest,"results.json",{"lock_sha256":ahead,"by_length":output,"original_64_pulse_reproduced":True,
                    "public_echo_objects":len(receipts),"public_echo_bytes":sum(r["bytes"] for r in receipts),
                    "source_echo_receipts":receipts,"max_qa_relative_error":qa,"formal_confirmation_scored":False})
    print("Original 64 pulse reproduced, added 128 and 256",sum(r["bytes"] for r in receipts),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    opts=parser.parse_args()
    if opts.verify:
        with TemporaryDirectory(prefix="aperture_repeat_",dir=HERE) as tmp:
            target=Path(tmp)
            run(target)
            if any((HERE/f).read_bytes()!=(target/f).read_bytes() for f in FILES):
                raise ValueError("Independent replay results changed")
        RAW["save"](HERE,"verification.json",{"byte_exact":{f:RAW["digest"](HERE/f) for f in FILES}})
    else:
        run(HERE)
