"""Retain only complete 64-pulse apertures with verified clocks across every internal edge."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.fft import fft,fftshift
from scipy.signal import fftconvolve
import zstandard
from signals import RESOLVE,fetch,shape_info,read,write,utc,GPS_EPOCH


def windows(packet):
    first=packet[0]
    t=np.array([r["coarse_time"]-first["coarse_time"]+r["fine_time"]-first["fine_time"] for r in packet])
    starts=np.arange(0,len(t)-63,16)
    count=np.array([r["pri_count"] for r in packet],dtype=np.int64)
    step=np.diff(t)
    ok=(np.diff(count)==1)&(abs(step-first["pri"])<2.e-5)
    return starts,[int(i) for i in starts if np.all(ok[i:i+63])],np.flatnonzero(~ok),step


def encode(group,source,metadata,epoch,dest,summary,expected_shape,swath,decimation,fs,packet):
    if summary.is_file() and (dest/"power.npy").is_file():return
    shape,chunk=shape_info(read(metadata/f"shape{group}.json"));rows,cols=shape;h,w=chunk
    p=packet[0]
    assert shape==list(expected_shape) and len(packet)==rows
    assert all(r["sync_marker_valid"] and not r["error_flag"] and r["signal_type_name"]=="echo" and r["swath_number"]==swath
               and r["range_decimation"]==decimation for r in packet)
    for key in ("tx_pulse_length","tx_pulse_start_freq","tx_ramp_rate","pri","rank","swst","samples_per_line"):
        assert all(r[key]==p[key] for r in packet)
    possible,starts,bad,steps=windows(packet)
    assert len(bad)>0 and starts
    chunks=dest/"chunks";chunks.mkdir(exist_ok=True)
    url=RESOLVE+source+f"/burst_{group}/echo/c/"
    def block(ij):
        i,j=ij
        data=fetch(url+f"{i}/{j}",chunks/f"{i}_{j}.zst")
        a=zstandard.ZstdDecompressor().decompress(data,max_output_size=h*w*8)
        return i,j,np.frombuffer(a,dtype="<c8").reshape(h,w),len(data)
    ij=[(i,j) for i in range((rows+h-1)//h) for j in range((cols+w-1)//w)]
    raw=np.empty((rows,cols),dtype="c8");size=0
    with ThreadPoolExecutor(12) as pool:
        for i,j,part,n in pool.map(block,ij):
            ni,nj=min(h,rows-i*h),min(w,cols-j*w);size+=n
            raw[i*h:i*h+ni,j*w:j*w+nj]=part[:ni,:nj]
    assert np.isfinite(raw).all() and raw.real.any() and raw.imag.any()
    n=round(fs*p["tx_pulse_length"]);t=np.arange(n)/fs
    replica=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t*t)).astype("c8")
    scale=np.linalg.norm(replica);rc=np.empty((rows,cols-n+1),dtype="c8")
    for i in range(0,rows,64):
        rc[i:i+64]=fftconvolve(raw[i:i+64],replica[::-1].conj()[None,:],mode="valid",axes=1)/scale
    err=max(abs(np.vdot(replica.astype("c16"),raw[i,j:j+n].astype("c16"))/scale-rc[i,j]) for i in (0,rows//2,rows-1)
            for j in (0,rc.shape[1]//2,rc.shape[1]-1))/np.max(abs(rc))
    assert err<1e-5
    del raw
    times=np.asarray([r["coarse_time"]+r["fine_time"]-((epoch-GPS_EPOCH).total_seconds()+18) for r in packet])
    win=np.hanning(64).astype("f4")[:,None];norm=float((win.astype(float)**2).sum());pe=0.
    power=np.lib.format.open_memmap(dest/"power.partial.npy",mode="w+",dtype="f4",shape=(len(starts),64,rc.shape[1]))
    for k,j in enumerate(starts):
        z=rc[j:j+64]*win;v=fftshift(fft(z,axis=0),axes=0)
        a=(v.real**2+v.imag**2)/norm;assert np.isfinite(a).all()
        energy=np.sum(abs(z)**2,dtype=float);pe=max(pe,float(abs(a.sum(dtype=float)*norm/64-energy)/energy));power[k]=a
    power.flush();sh=list(power.shape);del power
    assert pe<1e-6
    (dest/"power.partial.npy").replace(dest/"power.npy")
    starts=np.asarray(starts)
    write(dest/"clock.json",dict(centres_s=((times[starts]+times[starts+63])/2).tolist(),pri_s=p["pri"],
               rank_swst_s=p["rank"]*p["pri"]+p["swst"],pulse_start_indices=starts.tolist()))
    residual=np.abs(steps-p["pri"])
    write(summary,dict(group=group,first_utc=utc(packet[0]).isoformat(),last_utc=utc(packet[-1]).isoformat(),
          first_used_pulse_utc=utc(packet[starts[0]]).isoformat(),last_used_pulse_utc=utc(packet[starts[-1]+63]).isoformat(),
          raw_shape=shape,signal=f"baseline echo {source.split('-')[4].upper()} IW{swath-9}",finite_complex_samples=rows*cols,chunks=len(ij),
          compressed_bytes=size,power_shape=sh,fc_sample_rate_hz=fs,slant_spacing_m=299792458/(2*fs),
          doppler_bin_spacing_hz=1/(64*p["pri"]),direct_range_filter_rel_error=float(err),max_parseval_rel_error=pe,
          unused_trailing_pulses=int(rows-starts[-1]-64),candidate_complete_frames=len(possible),
          excluded_by_consecutive_header_checks=int(len(possible)-len(starts)),over_tolerance_edges=int(len(bad)),
          max_abs_adjacent_pri_error_us=float(residual.max()*1e6),pri_counts_contiguous=bool(np.all(np.diff([q["pri_count"] for q in packet])==1)),
          reject_if_edge_residual_us_at_least=20.))
