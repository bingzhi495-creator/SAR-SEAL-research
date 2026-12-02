"""Recompute both static short-aperture runs offline with complex128 range FFT and explicit slow-time DFT."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.fft import next_fast_len
import partial_static_rd as measure
from screen import HERE,read,write

fft_range=np.fft.fft


def convolution(raw,matched_replica,mode,axes):
    assert mode=="valid" and axes==1
    count=raw.shape[1]+matched_replica.shape[1]-1
    size=next_fast_len(count)
    spectrum=fft_range(raw.astype("c16"),n=size,axis=1)*fft_range(matched_replica.astype("c16"),n=size,axis=1)
    linear=np.fft.ifft(spectrum,axis=1)
    return linear[:,matched_replica.shape[1]-1:raw.shape[1]]


def aperture_dft(signal,axis=0):
    assert axis==0
    t=np.arange(signal.shape[0])
    matrix=np.exp((-2j*np.pi/len(t))*t[:,None]*t[None,:])
    return matrix @ signal.astype("c16")


def offline(url,path,br=None,size=None):
    raw=path.read_bytes()
    if size is not None:assert len(raw)==size
    return raw


def tables(d,official):
    max_error=0;rows=0
    for arm,values in d["central_contrast"].items():
        for peak,v in values.items():
            expected=official["central_contrast"][arm][peak]
            assert (v["n"],v["above_ring"])==(expected["n"],expected["above_ring"])
            delta=np.abs(np.array([v["median_dB"],*v["min_max_dB"]])-np.array([expected["median_dB"],*expected["min_max_dB"]]))
            max_error=max(max_error,float(delta.max()));rows+=1
    assert max_error<.00025
    return dict(arms_and_estimands=rows,max_absolute_aggregate_dB_difference=max_error)


def run(project,data):
    initial=read(HERE/"partial_static_rd.json")
    key,=[k for k,v in initial.items() if isinstance(v,dict) and "wrong_steering_deg_per_s" in v]
    out={}
    with patch.object(measure,"get",offline),patch.object(measure,"fftconvolve",convolution),patch.object(np.fft,"fft",aperture_dft),patch.object(Path,"write_text",return_value=0):
        for bad in (False,True):
            measured=measure.run(project,data,bad)
            expected=initial[key] if bad else initial
            name="invalid_IW1_product_scalar" if bad else "registered_IW2_AUX_INS"
            out[name]=tables(measured,expected)
            assert measured["echo_payload_bytes"]==expected["echo_payload_bytes"]
            assert abs(measured["median_angular_model_mismatch_Hz"]-expected["median_angular_model_mismatch_Hz"])<1e-8
            count="signed_center_higher_than_opposite" if bad else "signed_center_higher_than_opposite_at_site_contrast"
            assert measured[count]==expected[count]
            out[name].update(signed_beats_reverse_sites=measured[count],echo_bytes=measured["echo_payload_bytes"])
    return dict(stored_official_bytes_only=True,site_grid="Same timing, geometry, finite support and masks; independent complex128 frequency-domain linear convolution and explicit 96x96 DFT matrix",
                reference_extrema_and_counts_verified=True,checks=out)


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("project",type=Path);a.add_argument("data",type=Path)
    args=a.parse_args();write(HERE/"partial_static_verification.json",run(args.project,args.data))

