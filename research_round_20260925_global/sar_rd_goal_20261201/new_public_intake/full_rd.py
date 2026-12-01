"""Compute finite-support local range-Doppler power over a full archived IW3 burst."""
import json
import os

import numpy as np
from scipy.fft import fft, fftshift
from scipy.signal import fftconvolve

from catalog import HERE, save
from echo import download


def main():
    measured = json.loads((HERE/"full_burst.json").read_text())
    archive = json.loads((HERE/"private/footprints.json").read_text())
    product, = [k for k,v in archive.items() if v["product"] == measured["product"]]
    base = f"{product}/{measured['group']}"
    packet = json.loads(download(base+"/zarr.json"))["attributes"]["metadata"][0]
    assert measured["subswath"] == "IW3" and packet["range_decimation"] == 9
    fs = 4*37.53472224e6*5/16
    n = int(round(fs*packet["tx_pulse_length"]))
    t = np.arange(n)/fs
    replica = np.exp(2j*np.pi*(packet["tx_pulse_start_freq"]*t + .5*packet["tx_ramp_rate"]*t*t)).astype(np.complex64)
    inp = np.load(HERE/"private/iw3_burst1_echo.npy", mmap_mode="r")
    nr, nc = inp.shape
    valid = nc-n+1
    rc_file = HERE/"private/iw3_burst1_native_rc.npy"
    tmp = rc_file.with_suffix(".partial.npy")
    rc = np.lib.format.open_memmap(tmp,mode="w+",dtype=np.complex64,shape=(nr,valid))
    for row in range(0,nr,24):
        rc[row:row+24] = fftconvolve(inp[row:row+24], replica[::-1].conj()[None,:], mode="valid",axes=1)/np.linalg.norm(replica)
    peak = 0
    for row in range(0,nr,24):
        if not np.isfinite(rc[row:row+24]).all():
            raise ValueError("Nonfinite range-compressed output")
        peak = max(peak,float(np.max(np.abs(rc[row:row+24]))))
    rng = np.random.default_rng(43)
    diffs = []
    for i,j in zip(rng.integers(nr,size=8),rng.integers(valid,size=8)):
        direct = np.vdot(replica.astype(np.complex128),inp[i,j:j+n].astype(np.complex128))/np.linalg.norm(replica)
        diffs.append(abs(direct-rc[i,j]))
    win = np.hanning(64).astype(np.float32)
    norms = float(np.sum(win**2))
    medians = []
    energy_rel = []
    windows = range(0,nr-63,16)
    for row in windows:
        aperture = rc[row:row+64]*win[:,None]
        rd = fftshift(fft(aperture,axis=0),axes=0)
        power = rd.real*rd.real+rd.imag*rd.imag
        time_energy = np.sum(np.abs(aperture)**2,dtype=np.float64)
        freq_energy = np.sum(power,dtype=np.float64)/64
        energy_rel.append(abs(freq_energy-time_energy)/time_energy)
        medians.append(float(np.median(power)/norms))
    rel = float(max(diffs)/peak)
    if rel > 1e-5 or max(energy_rel) > 1e-5:
        raise ValueError("Failed direct correlation or FFT energy check")
    rc.flush()
    del rc
    os.replace(tmp, rc_file)
    save(HERE/"full_rd.json",dict(product=measured["product"], group=measured["group"], raw_shape=[nr,nc],
         range_compression="Nominal causal chirp; full-support correlation normalized to unit replica norm",
         fs_hz=fs, pri_s=packet["pri"], chirp_samples=n, valid_native_rc_shape=[nr,valid],
         window="Hann", window_pulses=64, hop_pulses=16, local_rd_shape=[len(windows),64,valid],
         final_pulses_outside_full_hop_grid=nr-(windows[-1]+64),
         range_sample_spacing_m=299792458/(2*fs), doppler_bin_spacing_hz=1/(64*packet["pri"]),
         median_of_window_power_medians=float(np.median(medians)), direct_correlation_relative_peak_error=rel,
         maximum_parseval_relative_error=float(max(energy_rel)), sensor_calibration_delay="unknown",
         input_to_legacy_detector="unregistered, unscored"))


if __name__ == "__main__":
    main()
