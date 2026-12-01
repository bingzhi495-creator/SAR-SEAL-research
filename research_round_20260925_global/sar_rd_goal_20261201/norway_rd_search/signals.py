"""Read and encode the complete baseline echo of two fixed historical IW1 groups."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import os
import sys

import numpy as np
from scipy.fft import fft,fftshift
from scipy.signal import fftconvolve
import zstandard

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("SAR_RD_RESEARCH_ROOT","E:/SAR/seal/research_notes/sar_rd_goal_20261201"))
DATA=Path(os.environ.get("SAR_RD_DATA_ROOT","D:/SAR_PUBLIC_RD_CONTINUATION_20261201"))
CACHE=DATA/HERE.name/"private"
SOURCE="s1a-iw-raw-s-vh-20240311t154317-20240311t154350-052936-06685c.zarr"
METADATA=DATA/"north_atlantic_source_check/instrument_cache"/SOURCE
EPOCH=datetime(2024,3,11,15,43,17,tzinfo=timezone.utc)
sys.path.insert(0,str(HERE.parent/"north_atlantic_source_check"))
from instrument import fetch,RESOLVE,read,write,shape_info,utc,GPS_EPOCH


def acquire(group):
    assert group in (30,33)
    return acquire_measured(group,SOURCE,METADATA,EPOCH,CACHE/str(group),HERE/f"signal_{group}.json",
                            (1409,23684),10,8,4*37.53472224e6*3/7)


def acquire_measured(group,source,metadata,epoch,dest,summary,expected_shape,swath,decimation,fs):
    chunks=dest/"chunks";chunks.mkdir(parents=True,exist_ok=True)
    if summary.exists() and (dest/"power.npy").exists():
        return
    url=RESOLVE+source+f"/burst_{group}/"
    packet=json.loads(fetch(url+"zarr.json",dest/"headers.json"))["attributes"]["metadata"]
    (rows,cols),(h,w)=shape_info(read(metadata/f"shape{group}.json"))
    assert len(packet)==rows and (rows,cols)==tuple(expected_shape)
    p=packet[0]
    keys=("swath_number","range_decimation","tx_pulse_length","tx_pulse_start_freq","tx_ramp_rate","pri","rank","swst","samples_per_line")
    assert all(all(q[k]==p[k] for k in keys) and q["swath_number"]==swath and q["range_decimation"]==decimation and q["sync_marker_valid"]
               and q["signal_type_name"]=="echo" and not q["error_flag"] for q in packet)
    times=np.asarray([q["coarse_time"]+q["fine_time"]-((epoch-GPS_EPOCH).total_seconds()+18) for q in packet])
    assert np.all(np.diff([q["pri_count"] for q in packet])==1) and max(abs(np.diff(times)-p["pri"]))<2.e-5
    nx=(cols+w-1)//w;ny=(rows+h-1)//h
    def block(ij):
        i,j=ij
        raw=fetch(url+f"echo/c/{i}/{j}",chunks/f"{i}_{j}.zst")
        n=zstandard.ZstdDecompressor().decompress(raw,max_output_size=h*w*8)
        return i,j,np.frombuffer(n,dtype="<c8").reshape(h,w),len(raw)
    raw=np.empty((rows,cols),dtype="c8")
    compressed=0
    with ThreadPoolExecutor(12) as ex:
        for i,j,a,n in ex.map(block,[(i,j) for i in range(ny) for j in range(nx)]):
            rr=min(h,rows-i*h);cc=min(w,cols-j*w)
            raw[i*h:i*h+rr,j*w:j*w+cc]=a[:rr,:cc];compressed+=n
    assert np.isfinite(raw).all() and raw.real.any() and raw.imag.any()
    n=round(fs*p["tx_pulse_length"]);t=np.arange(n)/fs
    replica=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t*t)).astype("c8")
    norm=np.linalg.norm(replica);rc=np.empty((rows,cols-n+1),dtype="c8")
    for j in range(0,rows,64):
        rc[j:j+64]=fftconvolve(raw[j:j+64],replica[::-1].conj()[None,:],mode="valid",axes=1)/norm
    err=max(abs(rc[i,j]-np.vdot(replica.astype("c16"),raw[i,j:j+n].astype("c16"))/norm) for i in (0,rows//2,rows-1)
            for j in (0,rc.shape[1]//2,rc.shape[1]-1))/np.max(abs(rc))
    assert err<1.e-5
    del raw
    win=np.hanning(64).astype("f4")[:,None];norm=float((win.astype(float)**2).sum())
    starts=np.arange(0,rows-63,16);maxerr=0.
    power=np.lib.format.open_memmap(dest/"power.partial.npy",mode="w+",dtype="f4",shape=(len(starts),64,rc.shape[1]))
    for k,j in enumerate(starts):
        inp=rc[j:j+64]*win
        v=fftshift(fft(inp,axis=0),axes=0)
        out=(v.real**2+v.imag**2)/norm
        assert np.isfinite(out).all() and out.min()>=0
        pt=np.sum(abs(inp)**2,dtype="f8")
        maxerr=max(maxerr,abs(out.sum(dtype="f8")*norm/64-pt)/pt)
        power[k]=out
    power.flush();sh=list(power.shape);del power
    assert maxerr<1.e-6
    (dest/"power.partial.npy").replace(dest/"power.npy")
    write(dest/"clock.json",dict(centres_s=((times[starts]+times[starts+63])/2).tolist(),pri_s=p["pri"],rank_swst_s=p["rank"]*p["pri"]+p["swst"]))
    write(summary,dict(group=group,first_utc=utc(packet[0]).isoformat(),last_utc=utc(packet[-1]).isoformat(),
        raw_shape=[rows,cols],signal=f"baseline echo {source.split('-')[4].upper()} IW{swath-9}",finite_complex_samples=rows*cols,chunks=ny*nx,compressed_bytes=compressed,
        power_shape=sh,fc_sample_rate_hz=fs,slant_spacing_m=299792458/(2*fs),doppler_bin_spacing_hz=1/(64*p["pri"]),
        direct_range_filter_rel_error=float(err),max_parseval_rel_error=float(maxerr),unused_trailing_pulses=int(rows-starts[-1]-64)))


if __name__=="__main__":
    for g in (30,33):
        acquire(g)
