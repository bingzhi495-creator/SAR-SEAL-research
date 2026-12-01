"""Independently check the archived samples, matched filter and saved Doppler power."""
from pathlib import Path
import argparse
import json

import numpy as np
import zstandard
from intake import HERE,save


def verify(folder,index):
    meta=json.loads((folder/"archive_echo_zarr.json").read_text())
    rows=json.loads((folder/"timing.json").read_text())
    clock=json.loads((folder/f"power_clock_{index}.json").read_text())
    raw=np.load(folder/"baseline_echo.npy",mmap_mode="r",allow_pickle=False)
    rc=np.load(folder/"native_rc.npy",mmap_mode="r",allow_pickle=False)
    power=np.load(folder/f"power_{index}.npy",mmap_mode="r",allow_pickle=False)
    h,w=meta["chunk_grid"]["configuration"]["chunk_shape"]
    p=rows[len(rows)//2]
    fs=37.53472224e6*1.25
    taps=round(p["tx_pulse_length"]*fs)
    assert raw.shape==tuple(meta["shape"]) and len(raw)==len(rows)
    assert rc.shape==(len(raw),raw.shape[1]-taps+1) and power.shape==(1+(len(raw)-64)//16,64,rc.shape[1])
    assert len(clock["centres_s"])==len(power)
    tau=np.arange(taps,dtype=float)/fs
    replica=np.exp(1j*np.pi*tau*(2*p["tx_pulse_start_freq"]+p["tx_ramp_rate"]*tau))
    replica/=np.sqrt(taps)
    replica_norm=np.linalg.norm(replica)
    filt_err=[];filt_amp=[]
    for row in (0,len(raw)//3,len(raw)//2,len(raw)-1):
        for col in (0,rc.shape[1]//5,rc.shape[1]-1):
            direct=replica.conj()@raw[row,col:col+taps].astype(complex)
            filt_err.append(abs(direct-rc[row,col]))
            filt_amp.append(abs(direct))
    iq_samples=0
    for i,j in [(0,0),(len(raw)//(2*h),raw.shape[1]//(2*w)),((len(raw)-1)//h,(raw.shape[1]-1)//w)]:
        archive=(folder/"echo_chunks"/f"{i}_{j}.zst").read_bytes()
        buf=zstandard.ZstdDecompressor().decompress(archive,max_output_size=h*w*8)
        block=np.frombuffer(buf,dtype="<c8").reshape(h,w)
        a=raw[i*h:(i+1)*h,j*w:(j+1)*w]
        assert np.array_equal(a,block[:a.shape[0],:a.shape[1]])
        iq_samples+=a.size
    n=np.arange(64)
    window=.5*(1-np.cos(2*np.pi*n/63))
    f=np.arange(-32,32)
    explicit=np.exp(-2j*np.pi*np.outer(f,n)/64)*window[None,:]
    squared_window_norm=window@window
    ap=(0,len(power)//3,len(power)//2,len(power)-1)
    col=(0,rc.shape[1]//3,rc.shape[1]-1)
    dft_max_rel=[]
    for a in ap:
        refs=abs(explicit@rc[16*a:16*a+64,list(col)].astype(complex))**2/squared_window_norm
        measured=power[a][:,list(col)]
        dft_max_rel.append(float(np.max(abs(measured-refs))/np.max(refs)))
    relative_filter=float(max(filt_err)/max(filt_amp))
    assert relative_filter<1e-5 and max(dft_max_rel)<1e-5 and abs(replica_norm-1)<1e-12
    return dict(archive_samples_bit_equal=int(iq_samples),independent_matched_filter_samples=len(filt_err),
                max_direct_error_over_peak_sampled_reference=relative_filter,
                independent_DFT_power_values=len(ap)*len(f)*len(col),
                max_DFT_error_relative_to_peak_within_test_aperture=max(dft_max_rel))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--private",type=Path,required=True)
    ap.add_argument("--indices",nargs="+",type=int,required=True)
    args=ap.parse_args()
    first=json.loads((HERE/"admission.json").read_text())["selected_group"]
    result={i:verify(args.private if i==first else args.private/"groups"/str(i),i) for i in args.indices}
    save(HERE/"verification.json",dict(verified_indices=args.indices,groups=result))
