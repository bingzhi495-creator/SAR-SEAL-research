"""Build an OpenSAR-compatible range axis when a real burst, SAFE window and calibration lag are known."""
import numpy as np
from scipy.signal import fftconvolve


def range_bounds(first_slc_sample, first_valid_sample, raw_rate, slc_rate, pulse_seconds, burst_width):
    """Reproduce the upstream inclusive first/last sample convention as a Python half-open slice."""
    ratio = raw_rate/slc_rate
    first = (first_slc_sample-first_valid_sample)*ratio
    last = (first_slc_sample+511-first_valid_sample)*ratio + pulse_seconds*raw_rate
    return max(0,int(np.floor(first))-1), min(burst_width,int(np.floor(last)))


def windowed_sinc(values):
    length = values.shape[1]
    if length < 2:
        raise ValueError("Need two or more native range samples")
    result = np.empty((len(values),512),np.complex64)
    for j,pos in enumerate(np.linspace(0,length-1,512)):
        lo = max(0,int(np.floor(pos-8)))
        hi = min(length,int(np.ceil(pos+8))+1)
        w = np.sinc(pos-np.arange(lo,hi))*np.hamming(hi-lo)
        result[:,j] = values[:,lo:hi] @ (w/w.sum())
    return result


def compress_to_grid(raw, fs, start_hz, ramp_hz_s, pulse_seconds, delay_seconds, sample_bounds):
    """Input is unaltered complex echo. Bounds and finite lag must be independently supplied."""
    start, stop = sample_bounds
    n = int(np.round(fs*pulse_seconds))
    if raw.ndim!=2 or not np.iscomplexobj(raw) or not np.isfinite(raw).all():
        raise ValueError("Expected finite complex lines of one burst")
    if not (0<=start<stop<=raw.shape[1]) or stop-start<=n or not np.isfinite(delay_seconds):
        raise ValueError("Fast-time extent or calibration lag missing")
    t = (np.arange(n)-n/2)/fs - delay_seconds
    ref = np.exp(2j*np.pi*((start_hz+ramp_hz_s*pulse_seconds/2)*t + ramp_hz_s*t*t/2))/n
    native = fftconvolve(raw[:,start:stop].astype(np.complex128),ref.conj()[None,::-1],mode="valid",axes=1)[:,:-1]
    return windowed_sinc(native.astype(np.complex64))
