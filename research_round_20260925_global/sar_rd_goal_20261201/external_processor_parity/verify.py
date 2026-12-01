"""Verify range-filter convention on fixed civil baseline echoes and analytic delay fixtures."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import fftconvolve
import zstandard
from conditioned_rc import compress_to_grid, range_bounds

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from acquire_positive import PublicSession

COMMIT = "192ded687391b536180af29d59c07ace9cb0344f"
URL = ("https://raw.githubusercontent.com/ESA-PhiLab/OpenSARInsight/" + COMMIT +
       "/backend/dataset_generation_scripts/l0_to_range_compressed/l0_to_range_compressed/scripts/")
FILES = {"range_compressed":"62c6eabe451935e2fb81fe40c193055930d636d9",
         "range_rescaler":"143976ec71ab18200633c0fd8707e8debf50ac10"}


def source(name):
    file = HERE/"private"/(name+".py")
    file.parent.mkdir(exist_ok=True)
    if not file.is_file():
        with PublicSession() as session:
            response = session.get(URL+name+".py", timeout=30)
            response.raise_for_status()
            file.write_bytes(response.content)
    data = file.read_bytes()
    actual = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    if actual!=FILES[name]:
        raise ValueError("Upstream source differs from pinned commit")
    spec = importlib.util.spec_from_file_location("reference_"+name,file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def echoes():
    feature = read(ROOT/"new_public_intake/echo_rd.json")
    folder = ROOT/"new_public_intake/private/echo"
    prefix = read(ROOT/"public_segment_geometry/baseline.json")["zarr"]+"_burst_0"
    meta = read(folder/(prefix+"_zarr.json"))["attributes"]["metadata"]
    desc = read(folder/(prefix+"_echo_zarr.json"))
    rows,width = desc["shape"]
    height,step = desc["chunk_grid"]["configuration"]["chunk_shape"]
    assert feature["original_burst_shape"]==[rows,width] and feature["group"]=="burst_0"
    start,end = feature["pulse_indices_half_open"]
    indices = [start,(start+end-1)//2,end-1]
    samples = np.empty((3,width),np.complex64)
    for i,row in enumerate(indices):
        for j,col in enumerate(range(0,width,step)):
            data = (folder/(prefix+f"_echo_c_{row//height}_{j}")).read_bytes()
            block = zstandard.ZstdDecompressor().decompress(data,max_output_size=height*step*8)
            n = min(width-col,step)
            samples[i,col:col+n] = np.frombuffer(block,dtype="<c8").reshape(height,step)[row%height,:n]
    for k in indices:
        assert meta[k]["signal_type_name"]=="echo" and not meta[k]["error_flag"] and meta[k]["sync_marker_valid"]
    return samples,meta[indices[0]],feature["result"],indices


def measure():
    data,packet,prior,indices = echoes()
    fs = prior["sample_rate_hz"]
    length,rate,start = (packet[k] for k in ("tx_pulse_length","tx_ramp_rate","tx_pulse_start_freq"))
    n = int(np.round(length*fs))
    params = {"RadarConfiguration":dict(TxPulseLength=length,SamplingFreq=fs,TxPulseRampRate=rate,TxPulseStartFreq=start)}
    model = source("range_compressed").range_compression
    resample = source("range_rescaler").rescale_range_compressed_data
    t = np.arange(n)/fs
    chirp = np.exp(2j*np.pi*(start*t + .5*rate*t*t))
    zero_delay_cal = chirp[None,:]
    shifted_cal = np.pad(zero_delay_cal,((0,0),(7,0)))
    tc = t-n/(2*fs)
    centered = np.exp(2j*np.pi*((start+rate*length/2)*tc + .5*rate*tc*tc))
    centered_gain = np.vdot(chirp,centered)/n
    # Inject an analytic point echo at sample 93, unrelated to any field target.
    analytic = np.pad(centered, (93,310))[None,:]
    peaks = []
    for cal in (zero_delay_cal, shifted_cal):
        out,nref = model(params,analytic,cal,params)
        peaks.append(int(np.abs(out[0,:-nref]).argmax()))
    assert peaks==[93,86]
    official,nref = model(params,data,zero_delay_cal,params)
    official = official[:,:-nref]
    local_replica = chirp.astype(np.complex64)
    local = fftconvolve(data,local_replica.conj()[None,::-1],mode="valid",axes=1)/np.linalg.norm(local_replica)
    assert local.shape[1]==official.shape[1]+1
    compared = local[:,:-1]
    gain = np.vdot(compared,official)/np.vdot(compared,compared)
    residual = np.linalg.norm(official-gain*compared)/np.linalg.norm(official)
    amp_corr = np.corrcoef(np.abs(official).ravel(),np.abs(compared).ravel())[0,1]
    # The same 512 output positions span only about 434 native intervals for IW2.
    ref_fs = 4*37.53472224e6*3/7
    native_width = int(np.round(511*fs/ref_fs))+1
    ref_col = official.shape[1]//2
    lo = ref_col-native_width//2
    hi = lo+native_width
    correct = np.asarray(resample(official[:,lo:hi],scaled_size=512,window_size=8,window_type="hamming"))
    parity = {}
    bounds = range_bounds(9217,19,fs,ref_fs,length,data.shape[1])
    for lag,cal in ((0,zero_delay_cal),(7,shifted_cal)):
        example,nref = model(params,data[:,bounds[0]:bounds[1]],cal,params)
        target = np.asarray(resample(example[:,:-nref],scaled_size=512))
        reproduced = compress_to_grid(data,fs,start,rate,length,lag/fs,bounds)
        error = float(np.linalg.norm(target-reproduced)/np.linalg.norm(target))
        if error>=2e-6:
            raise ValueError("Independent implementation failed conditioned parity test")
        parity[str(lag)] = error
    central = official[:,ref_col-256:ref_col+256]
    x = np.arange(native_width,dtype=float)
    # A bandlimited synthetic range wave is invariant in physical frequency under the author's resampler.
    tone = np.exp(2j*np.pi*x/32)
    analytic_out = np.exp(2j*np.pi*np.linspace(0,native_width-1,512)/32)
    actual_tone = np.asarray(resample(tone[None,:],scaled_size=512))[0]
    tone_error = np.max(np.abs(actual_tone[16:-16]-analytic_out[16:-16]))
    assert tone_error < .02
    return dict(pinned_opensar_source_commit=COMMIT,source_git_blobs=FILES,
        public_clean_burst=0,rows=indices,fast_time_samples=data.shape[1],chirp_samples=n,
        nominal_frequency_difference_hz=float(rate*(length-n/fs)/2),
        centered_vs_start_chirp_coherence=float(abs(centered_gain)),
        analytic_delay_samples=[0,7],analytic_echo_onset=93,official_peaks=peaks,
        author_trimmed_fast_time=official.shape[1],local_valid_fast_time=local.shape[1],
        real_rc_best_constant_gain_abs=float(abs(gain)), real_complex_relative_residual_after_gain=float(residual),
        real_amplitude_corr=float(amp_corr),calibration_for_this_comparison="analytic zero lag, true instrument lag unverified",
        example_native_width=native_width,example_old_output_width=512,
        raw_native_spacing_m=299792458/(2*fs),example_slc_grid_spacing_m=299792458/(2*ref_fs),
        span_old_512_native_m=511*299792458/(2*fs),
        example_target_raw_width_span_m=(native_width-1)*299792458/(2*fs),
        same_midpoint_unrescaled_vs_rescaled_amplitude_correlations=[
            float(np.corrcoef(np.abs(a),np.abs(b))[0,1]) for a,b in zip(correct,central)],
        tone_interior_max_error=float(tone_error),independent_grid_relative_error_by_assumed_lag=parity,
        illustrative_first_slc_sample=9217,illustrative_first_valid_sample=19,
        illustrative_zero_based_raw_slice=bounds,model_test=False)


if __name__=="__main__":
    (HERE/"checks.json").write_text(json.dumps(measure(),indent=2,allow_nan=False)+"\n",encoding="utf8")
