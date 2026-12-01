"""Measure a local RD from unmodified, released baseline I/Q and packet timing; no vessel inputs."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
import sys

import numpy as np
import zstandard
from scipy.signal import fftconvolve

from catalog import HERE, HF, BUCKET, RESOLVE, save
sys.path.insert(0,str(HERE.parent))
from acquire_positive import PublicSession, write_atomic
from local_rd_input.frames import analyze
from power_rd_projection.project_power import check_input


def fetch(path):
    with PublicSession() as session:
        for attempt in range(3):
            try:
                r=session.get(path,timeout=45)
                r.raise_for_status()
                return r.content
            except OSError:
                if attempt==2:raise


def download(path):
    name=path.replace("/","_")
    cache=HERE/"private/echo"/name
    cache.parent.mkdir(parents=True,exist_ok=True)
    if cache.is_file():return cache.read_bytes()
    data=fetch(RESOLVE+path)
    write_atomic(cache,data)
    return data


def transform(raw, packet):
    rdec=packet["range_decimation"]
    ratio={8:3/7,11:4/11,9:5/16}[rdec]
    fs=4*37.53472224e6*ratio
    pri=packet["pri"]
    n=int(round(fs*packet["tx_pulse_length"]))
    t=np.arange(n)/fs
    pulse=np.exp(2j*np.pi*(packet["tx_pulse_start_freq"]*t+.5*packet["tx_ramp_rate"]*t*t)).astype(np.complex64)
    # Valid cross-correlation: column j denotes the first fast-time sample of a full replica.
    rc=fftconvolve(raw,pulse[::-1].conj()[None,:],mode="valid",axes=1)/np.linalg.norm(pulse)
    mid=rc.shape[1]//2
    window=rc[:,mid-256:mid+256]
    archived,centers=analyze(window)
    same_power=np.square(np.abs(archived)).astype(np.float32)
    check_input(same_power,centers,len(raw))
    rng=np.random.default_rng(43)
    tests=[]
    for i,j in zip(rng.integers(len(rc),size=8),rng.integers(rc.shape[1],size=8)):
        direct=np.vdot(pulse.astype(np.complex128),raw[i,j:j+n].astype(np.complex128))/np.linalg.norm(pulse)
        tests.append(abs(direct-rc[i,j]))
    direct_error=max(tests)/max(np.max(np.abs(rc)),1e-8)
    win=np.hanning(64)
    pwr=[]
    parseval=[]
    for start in range(0,len(rc)-63,16):
        aperture=rc[start:start+64]*win[:,None]
        rd=np.fft.fftshift(np.fft.fft(aperture,axis=0),axes=0)
        power=(rd.real**2+rd.imag**2)/np.sum(win**2)
        energy=np.sum(np.abs(aperture)**2)
        parseval.append(abs(np.sum(np.abs(rd)**2)/64-energy)/energy)
        pwr.append(float(np.median(power)))
    if not pwr or max(parseval)>1e-10 or direct_error>1e-5:raise ValueError("Signal arithmetic failed")
    inner=np.fft.fftshift(np.fft.fft(window[:64]*win[:,None],axis=0,norm="ortho"),axes=0)
    k=int(np.where(centers==32)[0][0])
    power_error=np.linalg.norm(np.abs(inner)**2-same_power[k])/np.linalg.norm(same_power[k])
    if power_error>1e-5:raise ValueError("Published training frame convention mismatch")
    np.savez(HERE/"private/center_frames.npz",power=same_power,centers=centers,sample_count=len(raw))
    return dict(sample_rate_hz=fs,pri_s=pri,prf_hz=1/pri,chirp_samples=n,
                tx_pulse_length_s=packet["tx_pulse_length"],tx_start_hz=packet["tx_pulse_start_freq"],
                tx_ramp_hz_s=packet["tx_ramp_rate"],valid_rc_shape=list(rc.shape),window_pulses=64,
                window_step=16,rd_frequency_step_hz=1/(64*pri),rd_range_sample_spacing_m=299792458/(2*fs),
                rd_shape=[len(pwr),64,rc.shape[1]],median_of_each_window_power_medians=float(np.median(pwr)),
                rc_direct_relative_error=float(direct_error),parseval_max_relative_error=max(parseval),
                training_512_column_centered_power_shape=list(same_power.shape),power_input_shape_contract=True,
                numerical_relative_power_difference_vs_training_frontend=float(power_error))


def main():
    records=json.loads((HERE/"private/footprints.json").read_text())
    product,=[k for k in records if "20240403t052434" in k]
    listing=json.loads(fetch(HF+"/api/buckets/"+BUCKET+"/tree/"+product+"?recursive=false&limit=1000"))
    groups=[v for v in listing if v["path"].split("/")[-1].startswith("burst_")]
    root=json.loads(download(product+"/zarr.json"))["attributes"]
    assert records[product]["product"]==root["l0_name"]
    base=product+"/burst_0"
    packets=json.loads(download(base+"/zarr.json"))["attributes"]["metadata"]
    desc=json.loads(download(base+"/echo/zarr.json"))
    rows,cols=desc["shape"]
    h,w=desc["chunk_grid"]["configuration"]["chunk_shape"]
    assert len(packets)==rows and desc["data_type"]=="complex64" and [c["name"] for c in desc["codecs"]]==["bytes","zstd"]
    assert desc["codecs"][0]["configuration"]["endian"]=="little"
    # Fixed central strip and all range columns; no image or vessel inspection to select rows.
    first_chunk=rows//(2*h)-1
    stop_chunk=first_chunk+3
    keys=[(i,j) for i in range(first_chunk,stop_chunk) for j in range((cols+w-1)//w)]
    def chunk(index):
        i,j=index
        data=download(f"{base}/echo/c/{i}/{j}")
        unpack=zstandard.ZstdDecompressor().decompress(data,max_output_size=h*w*8)
        return np.frombuffer(unpack,dtype="<c8").reshape(h,w),len(data)
    raw=np.zeros(((stop_chunk-first_chunk)*h,cols),np.complex64)
    byte_count=0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (i,j),(a,nbytes) in zip(keys,pool.map(chunk,keys)):
            byte_count+=nbytes
            width=min(w,cols-j*w)
            raw[(i-first_chunk)*h:(i-first_chunk+1)*h,j*w:j*w+width]=a[:,:width]
    selected=packets[first_chunk*h:stop_chunk*h]
    variables=("swath_number","range_decimation","tx_ramp_rate","tx_pulse_start_freq","tx_pulse_length","pri","swst","rank","signal_type_name")
    if any(len({v[k] for v in selected})!=1 for k in variables) or any(v["error_flag"] or not v["sync_marker_valid"] or v["signal_type_name"]!="echo" for v in selected):raise ValueError("Packet mode mismatch")
    counts=[v["pri_count"] for v in selected]
    if np.any(np.diff(counts)!=1) or not np.isfinite(raw).all() or not raw.any():raise ValueError("Missing signal")
    times=np.array([v["coarse_time"]+v["fine_time"] for v in selected])
    if max(abs(np.diff(times)-selected[0]["pri"]))>1/65536:raise ValueError("Clock discontinuity")
    save(HERE/"echo_rd.json",dict(product=root["l0_name"],burst_groups=len(groups),ephemeris_rows=len(root["ephemeris"]),
        group="burst_0",published_polarization=product.split("-")[4],original_burst_shape=desc["shape"],
        pulse_indices_half_open=[first_chunk*h,stop_chunk*h],decoded_shape=list(raw.shape),compressed_echo_bytes=byte_count,
        decoded_nonzero_complex_samples=int(np.count_nonzero(raw)),pulse_count_contiguous=True,
        gps_to_utc_offset_s=18,packet_start_end_utc=[(datetime(1980,1,6)+timedelta(seconds=float(t)-18)).isoformat() for t in (times[0],times[-1])],
        range_decimation=selected[0]["range_decimation"],input_array="echo",result=transform(raw,selected[0])))


if __name__=="__main__":main()
