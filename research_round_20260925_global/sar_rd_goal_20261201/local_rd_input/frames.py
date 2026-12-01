"""Coherent local Doppler frames indexed by slow time, with a reversible sampling convention."""
import numpy as np
from scipy import fft


WINDOW_LENGTH = 64
HOP = 16
TAPER = np.hanning(WINDOW_LENGTH).astype(np.float32)


def analyze(signal):
    if signal.ndim != 2 or not np.iscomplexobj(signal) or not np.isfinite(signal).all() or not signal.shape[0]:
        raise ValueError("Expected finite, nonempty complex range-compressed samples")
    centers=np.arange(0,signal.shape[0],HOP,dtype=np.int64)
    pad=np.pad(signal,((WINDOW_LENGTH//2,WINDOW_LENGTH//2-1),(0,0)))
    spans=np.lib.stride_tricks.sliding_window_view(pad,WINDOW_LENGTH,axis=0)[::HOP]
    frames=fft.fftshift(fft.fft(spans*TAPER,axis=-1,norm="ortho"),axes=-1)
    return np.ascontiguousarray(frames.transpose(0,2,1)),centers


def synthesize(frames, centers, samples):
    if (frames.ndim!=3 or not np.iscomplexobj(frames) or not np.isfinite(frames).all()
        or frames.shape[1]!=WINDOW_LENGTH or samples<=0 or len(frames)!=len(centers)
        or not np.array_equal(np.arange(0,samples,HOP),centers)):
        raise ValueError("Expected all phase-coherent frames on the declared regular slow-time grid")
    tapered=fft.ifft(fft.ifftshift(frames,axes=1),axis=1,norm="ortho")
    output=np.zeros((samples,frames.shape[2]),dtype=tapered.dtype)
    weights=np.zeros(samples,dtype=np.float32)
    for k,center in enumerate(centers):
        start=int(center)-WINDOW_LENGTH//2
        l=max(0,start)
        r=min(samples,start+WINDOW_LENGTH)
        local=slice(l-start,r-start)
        window=TAPER[local]
        output[l:r]+=tapered[k,local]*window[:,None]
        weights[l:r]+=window**2
    if not np.all(weights>0):
        raise ValueError("Local frames leave an unobserved time interval")
    return output/weights[:,None]
