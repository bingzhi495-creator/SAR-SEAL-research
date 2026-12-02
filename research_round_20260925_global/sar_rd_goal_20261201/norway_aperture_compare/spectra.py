"""Build the 128-pulse periodograms from archived ESA baseline IQ; no reference data."""
import sys
from pathlib import Path
import numpy as np
from scipy.fft import fft,fftshift
from scipy.signal import fftconvolve
import zstandard

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"norway_rd_search"))
import signals as old
ROOT=old.ROOT;DATA=old.DATA;LOCAL=DATA/HERE.name
read=old.read

def save(name,obj):
    old.write(HERE/name,obj)


def measured_range_compression(g):
    cache=old.CACHE/str(g)
    packet=read(cache/"headers.json")["attributes"]["metadata"]
    p=packet[0];nrow=len(packet);ncol=p["samples_per_line"]
    assert g in (30,33) and nrow==1409 and all(r["sync_marker_valid"] and r["signal_type_name"]=="echo" for r in packet)
    shape,chunk=old.shape_info(read(old.METADATA/f"shape{g}.json"))
    assert shape==[nrow,ncol]
    h,w=chunk
    raw=np.empty(shape,dtype="<c8")
    for i in range((nrow+h-1)//h):
        for j in range((ncol+w-1)//w):
            buf=zstandard.ZstdDecompressor().decompress((cache/"chunks"/f"{i}_{j}.zst").read_bytes(),max_output_size=h*w*8)
            a=np.frombuffer(buf,dtype="<c8").reshape(h,w)
            ni=min(h,nrow-i*h);nj=min(w,ncol-j*w)
            raw[i*h:i*h+ni,j*w:j*w+nj]=a[:ni,:nj]
    assert np.isfinite(raw).all()
    fs=4*37.53472224e6*3/7
    npulse=round(fs*p["tx_pulse_length"])
    t=np.arange(npulse)/fs
    pulse=np.exp(2j*np.pi*(p["tx_pulse_start_freq"]*t+.5*p["tx_ramp_rate"]*t*t)).astype("c8")
    norm=np.linalg.norm(pulse)
    rc=np.empty((nrow,ncol-npulse+1),dtype="c8")
    for i in range(0,nrow,64):
        rc[i:i+64]=fftconvolve(raw[i:i+64],pulse[::-1].conj()[None,:],mode="valid",axes=1)/norm
    return rc,packet


def compute(g):
    rc,packet=measured_range_compression(g)
    cache=old.CACHE/str(g)
    p=packet[0]
    nrow=len(packet)
    orig=np.load(cache/"power.npy",mmap_mode="r",allow_pickle=False)
    starts=np.arange(0,nrow-127,16)
    assert len(starts)==81 and (np.arange(0,nrow-63,16)[2:-2]==starts+32).all()
    times=np.array([r["coarse_time"]+r["fine_time"]-((old.EPOCH-old.GPS_EPOCH).total_seconds()+18) for r in packet])
    centers=np.array(read(cache/"clock.json")["centres_s"])[2:-2]
    diff=float(np.max(np.abs(centers-(times[starts]+times[starts+127])*.5)))
    assert diff<2.e-5
    clock=dict(centres_s=centers.tolist(),pri_s=p["pri"],rank_swst_s=p["rank"]*p["pri"]+p["swst"])
    old.write(LOCAL/f"clock_{g}.json",clock)
    old_max=0.;checks={};new=LOCAL/f"p128_{g}.npy"
    for n in (64,128):
        win=np.hanning(n).astype("f4")[:,None]
        energy=float(np.sum(win.astype(float)**2))
        frame_starts=starts if n==128 else starts+32
        spec=np.lib.format.open_memmap(new.with_suffix(".partial.npy"),mode="w+",dtype="f4",shape=(81,n,rc.shape[1])) if n==128 else None
        parseval=0.;manual=0.
        for k,j in enumerate(frame_starts):
            z=rc[j:j+n]*win
            ft=fftshift(fft(z,axis=0),axes=0)
            power=(ft.real**2+ft.imag**2)/energy
            assert np.isfinite(power).all() and power.min()>=0
            err=abs(np.sum(power,dtype=float)*energy/n-np.sum(np.abs(z)**2,dtype=float))/np.sum(np.abs(z)**2,dtype=float)
            parseval=max(parseval,float(err))
            if n==128:spec[k]=power
            else:old_max=max(old_max,float(np.abs(power-orig[k+2]).max()/max(1.,power.max())))
            if k in (0,20,40,60,80):
                for b in (0,n//2-1,n//2,n//2+1,n-1):
                    check=np.exp(-2j*np.pi*(b-n//2)*np.arange(n)/n)@z[:,::401].astype("c16")
                    manual=max(manual,float(np.max(abs(check-ft[b,::401]))/np.max(abs(ft[:,::401]))))
        if spec is not None:
            spec.flush();del spec
            new.with_suffix(".partial.npy").replace(new)
        assert manual<1.e-5 and parseval<1.e-6
        checks[str(n)]=dict(parseval_max_relative_error=parseval,selected_direct_dft_relative_error=manual,window_energy=energy,
            frequency_spacing_hz=1/(n*p["pri"]),real_endpoint_span_s=(n-1)*p["pri"],samples=n,fft_size=n)
    assert old_max<1.e-6
    save(f"signals_{g}.json",dict(group=g,measured_pulses=nrow,slant_samples=rc.shape[1],common_frames=81,old_full_frames=85,
        first_last_pulse_center=[63.5,1343.5],maximum_endpoint_center_clock_difference_seconds=diff,
        old_common_frame_max_relative_difference=old_max,windows=checks))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("group",type=int);compute(p.parse_args().group)
