"""Only this stage reads measured complex echoes; it outputs nonnegative local RD power."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.fft import fft,fftshift

HERE=Path(__file__).resolve().parent
LOCAL=HERE/"private"
LOCAL.mkdir(exist_ok=True)
sys.path.insert(0,str(HERE.parent/"range_grid_validation"))
from validate_grid import GPS_AT_REF
from acquire import save


def main(group,rc_path,header_path,directory=LOCAL,report_dir=HERE):
    rc=np.load(rc_path,mmap_mode="r")
    packets=json.loads(header_path.read_text())
    expected_cols=packets[0]["samples_per_line"]-round(4*37.53472224e6*5/16*packets[0]["tx_pulse_length"])+1
    assert rc.shape==(1410,expected_cols) and len(packets)==len(rc)
    assert all(v["swath_number"]==12 for v in packets)
    times=np.array([r["coarse_time"]+r["fine_time"]-GPS_AT_REF for r in packets])
    pri=packets[0]["pri"]
    assert np.diff(times).min()>0 and np.max(abs(np.diff(times)-pri))<2e-5
    win=np.hanning(64).astype(np.float32)
    norm=float(np.sum(win.astype(float)**2))
    starts=list(range(0,len(rc)-63,16))
    temp=directory/f"power_{group}.partial.npy"
    power=np.lib.format.open_memmap(temp,mode="w+",dtype=np.float32,shape=(len(starts),64,rc.shape[1]))
    errs=[]
    center=[]
    for w,start in enumerate(starts):
        segment=rc[start:start+64]*win[:,None]
        spectrum=fftshift(fft(segment,axis=0),axes=0)
        p=(spectrum.real**2+spectrum.imag**2)/norm
        ptime=np.sum(abs(segment)**2,dtype=np.float64)
        assert np.isfinite(p).all() and p.min()>=0
        errs.append(abs(p.sum(dtype=np.float64)*norm/64-ptime)/ptime)
        center.append(float(.5*(times[start]+times[start+63])))
        power[w]=p
    assert max(errs)<1e-6
    power.flush()
    del power
    temp.replace(directory/f"power_{group}.npy")
    save(directory/f"power_clock_{group}.json",dict(centres_s=center,pri_s=pri,rank_swst_s=packets[0]["rank"]*pri+packets[0]["swst"]))
    save(report_dir/f"encoding_{group}.json",dict(input_source="historical native VH range-compressed baseline",
         group=group,shape=[len(starts),64,rc.shape[1]],dtype="float32",phase_preserved=False,
         fft_window=64,hop=16,frequency_bin_hz=1/pri/64,
         trailing_pulses_excluded=len(rc)-starts[-1]-64,max_relative_parseval_error=max(errs)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",type=int,choices=[1,4])
    p.add_argument("native_rc",type=Path)
    p.add_argument("packet_times",type=Path)
    args=p.parse_args()
    main(args.group,args.native_rc,args.packet_times)
