"""Admit the first complete IW3 in one archived VV acquisition using packet order alone."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
import argparse
import json
from pathlib import Path
import sys
from time import time

import numpy as np
from scipy.fft import fft,fftshift
from scipy.signal import fftconvolve
import zstandard

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from acquire_positive import PublicSession, write_atomic

BUCKET="ESA-philab/RFInject-v1-L0"
SLUG="s1a-iw-raw-s-vv-20241026t050838-20241026t050910-056269-06e3f0.zarr"
BASE="https://huggingface.co/buckets/"+BUCKET+"/resolve/"+SLUG+"/"
API="https://huggingface.co/api/buckets/"+BUCKET+"/tree/"+SLUG+"?recursive=false&limit=1000"
GPS=datetime(1980,1,6,tzinfo=timezone.utc)
ORIGIN=datetime(2024,10,26,5,8,38,tzinfo=timezone.utc)
KEYS=("coarse_time","fine_time","pri","pri_count","rank","swst","swl","range_decimation","tx_pulse_length",
      "samples_per_line","swath_number","tx_ramp_rate","tx_pulse_start_freq","azimuth_beam_address")


def save(p,v):
    write_atomic(p,(json.dumps(v,indent=2,allow_nan=False)+"\n").encode())


def cached(url,path):
    if path.is_file():return path.read_bytes()
    path.parent.mkdir(parents=True,exist_ok=True)
    for attempt in range(4):
        try:
            with PublicSession() as sess:
                params={} if attempt==0 else {"public_retry":int(time())}
                response=sess.get(url,params=params,timeout=(10,50))
                response.raise_for_status()
                body=response.content
            write_atomic(path,body)
            return body
        except OSError:
            if attempt==3:raise


def meta(private,suffix):
    return json.loads(cached(BASE+suffix,private/"inventory"/suffix.replace("/","_")))


def times(rows):
    return np.array([r["coarse_time"]+r["fine_time"] for r in rows])


def utc(t):return (GPS+timedelta(seconds=float(t)-18)).isoformat(timespec="microseconds")


def select(private):
    entries=json.loads(cached(API,private/"inventory"/"directory.json"))
    ids=sorted(int(v["path"].split("burst_")[-1]) for v in entries if v["type"]=="directory" and "/burst_" in v["path"])
    assert ids==list(range(len(ids))) and len(ids)>=10
    header=meta(private,"zarr.json")["attributes"]
    product=header["l0_name"]
    assert product.startswith("S1A_IW_RAW__0S") and "_056269_06E3F0_" in product
    def first_groups(index):
        prefix=f"burst_{index}/"
        rows=meta(private,prefix+"zarr.json")["attributes"]["metadata"]
        desc=meta(private,prefix+"echo/zarr.json")
        beam={p["swath_number"] for p in rows}
        assert len(beam)==1 and int(desc["shape"][0])==len(rows)
        assert all(p["signal_type"]==0 and p["sync_marker_valid"] and not p["error_flag"] and p["samples_per_line"]==desc["shape"][1] for p in rows)
        t=times(rows)
        assert np.all(np.diff(t)>0) and np.all(np.diff([r["pri_count"] for r in rows])==1)
        return index,beam.pop(),rows,desc
    with ThreadPoolExecutor(6) as pool:first=list(pool.map(first_groups,ids[:10]))
    assert all(times(a[2])[-1]<times(b[2])[0] for a,b in zip(first,first[1:]))
    iw=[r for r in first if r[1]==12]
    peers=[len(r[2]) for r in iw if r[0] not in (ids[0],ids[-1])]
    assert len(peers)>=2 and len(set(peers))==1
    index,_,rows,desc=next(r for r in iw if len(r[2])==peers[0])
    t=times(rows)
    assert max(abs(np.diff(t)-rows[0]["pri"]))<2e-5
    save(private/"timing.json",[{k:p[k] for k in KEYS} for p in rows])
    save(private/"archive_echo_zarr.json",desc)
    source=dict(source_product=product,public_zarr=SLUG,baseline_input="echo",channel="VV",instrument_groups=len(ids),
                early_groups_checked=len(first),early_IW3_indices=[r[0] for r in iw],
                early_IW3_pulse_counts=[len(r[2]) for r in iw],nominal_from_interior_groups=peers[0],
                selected_group=index,swath="IW3",source_array_shape=desc["shape"],recorded_UTC_first_last=[utc(t[0]),utc(t[-1])],
                telemetry_clock_max_PRI_deviation_seconds=float(np.max(np.abs(np.diff(t)-rows[0]["pri"]))),radiometric_data_used_in_selection=False)
    save(HERE/"admission.json",source)
    return index,rows,desc


def measure(private,index,rows,desc):
    nrow,ncol=desc["shape"]
    h,w=desc["chunk_grid"]["configuration"]["chunk_shape"]
    assert desc["data_type"]=="complex64" and [v["name"] for v in desc["codecs"]]==["bytes","zstd"] and desc["codecs"][0]["configuration"]["endian"]=="little"
    fixed=("pri","rank","swst","range_decimation","tx_pulse_length","tx_ramp_rate","tx_pulse_start_freq")
    assert all(len({p[k] for p in rows})==1 for k in fixed) and rows[0]["range_decimation"]==9
    p=rows[0]
    fs=4*37.53472224e6*5/16
    n=round(fs*p["tx_pulse_length"])
    t=np.arange(n)/fs
    replica=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t*t)).astype(np.complex64)
    norm=np.linalg.norm(replica)
    def block(ij):
        i,j=ij
        url=BASE+f"burst_{index}/echo/c/{i}/{j}"
        blob=cached(url,private/"echo_chunks"/f"{i}_{j}.zst")
        buf=zstandard.ZstdDecompressor().decompress(blob,max_output_size=h*w*8)
        return j,np.frombuffer(buf,dtype="<c8").reshape(h,w),len(blob)
    raw=np.lib.format.open_memmap(private/"baseline_echo.partial.npy",mode="w+",dtype="<c8",shape=(nrow,ncol))
    rc=np.lib.format.open_memmap(private/"native_rc.partial.npy",mode="w+",dtype="<c8",shape=(nrow,ncol-n+1))
    first_error=peak=0.
    finite=nonzero=compressed=0
    nx=(ncol+w-1)//w
    with ThreadPoolExecutor(8) as pool:
        for y in range((nrow+h-1)//h):
            height=min(h,nrow-y*h)
            span=slice(y*h,y*h+height)
            for x,a,nbytes in pool.map(block,[(y,j) for j in range(nx)]):
                width=min(w,ncol-x*w)
                part=a[:height,:width]
                if not np.isfinite(part).all():raise ValueError("Nonfinite baseline echo")
                raw[span,x*w:x*w+width]=part
                finite+=part.size
                nonzero+=int(np.count_nonzero(part))
                compressed+=nbytes
            out=fftconvolve(raw[span],replica[::-1].conj()[None,:],mode="valid",axes=1)/norm
            assert np.isfinite(out).all()
            for col in (0,out.shape[1]//2,out.shape[1]-1):
                direct=np.vdot(replica.astype(np.complex128),raw[y*h,col:col+n].astype(np.complex128))/norm
                first_error=max(first_error,float(abs(direct-out[0,col])))
            peak=max(peak,float(np.abs(out).max()))
            rc[span]=out
    assert first_error/peak<1e-5 and finite==nrow*ncol and nonzero
    raw.flush();rc.flush()
    del raw,rc
    (private/"baseline_echo.partial.npy").replace(private/"baseline_echo.npy")
    (private/"native_rc.partial.npy").replace(private/"native_rc.npy")
    return dict(baseline_shape=[nrow,ncol],measured_finite_IQ=finite,measured_nonzero_IQ=nonzero,
                compressed_source_bytes=compressed,chunk_shape=[h,w],compressed_chunks=((nrow+h-1)//h)*nx,
                sample_rate_hz=fs,chirp_samples=n,valid_range_columns=ncol-n+1,range_decimation=p["range_decimation"],
                pulse_interval_seconds=p["pri"],direct_correlation_max_difference_over_global_peak=first_error/peak)


def spectrum(private,index,rows):
    x=np.load(private/"native_rc.npy",mmap_mode="r",allow_pickle=False)
    starts=np.arange(0,len(x)-63,16)
    window=np.hanning(64).astype(np.float32)
    norm=float(np.sum(window.astype(float)**2))
    tgt=private/f"power_{index}.partial.npy"
    power=np.lib.format.open_memmap(tgt,mode="w+",dtype="<f4",shape=(len(starts),64,x.shape[1]))
    err=[]
    for i,start in enumerate(starts):
        aperture=x[start:start+64]*window[:,None]
        spectrum=fftshift(fft(aperture,axis=0),axes=0)
        q=(spectrum.real**2+spectrum.imag**2)/norm
        assert np.isfinite(q).all() and q.min()>=0
        e=np.sum(np.abs(aperture)**2,dtype=np.float64)
        err.append(abs(q.sum(dtype=np.float64)*norm/64-e)/e)
        power[i]=q
    assert max(err)<1e-6
    shape=list(power.shape)
    power.flush()
    del power
    tgt.replace(private/f"power_{index}.npy")
    secs=times(rows)-((ORIGIN-GPS).total_seconds()+18)
    pc=rows[0]
    save(private/f"power_clock_{index}.json",dict(centres_s=((secs[starts]+secs[starts+63])/2).tolist(),
         epoch_utc=ORIGIN.isoformat(),pri_s=pc["pri"],rank_swst_s=pc["rank"]*pc["pri"]+pc["swst"]))
    return dict(local_power_shape=shape,window="Hann symmetric 64 slow-time pulses",hop=16,fft_doppler_bins=64,
         trailing_pulses_excluded=int(len(x)-starts[-1]-64),doppler_bin_spacing_hz=1/(64*pc["pri"]),max_relative_Parseval_error=float(max(err)))


def main(private,select_only):
    private.mkdir(parents=True,exist_ok=True)
    i,rows,desc=select(private)
    if not select_only:
        rec=measure(private,i,rows,desc)
        rec.update(spectrum(private,i,rows))
        save(HERE/"signal.json",rec)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--private",type=Path,required=True)
    ap.add_argument("--select-only",action="store_true")
    args=ap.parse_args()
    main(args.private,args.select_only)
