"""Pulse-index shift theorem in measured RC samples, complete squared spectra and time-tagged spectra."""
from collections import defaultdict
import sys
import numpy as np
from inventory import DAYS,HERE,ROOT,build,put
sys.path.insert(0,str(ROOT/"local_rd_input"))
from frames import analyze,HOP

OFFSETS=(16,48)


def relative(a,b):
    denom=np.sum(np.abs(a)**2)
    assert denom>0
    return float(np.sqrt(np.sum(np.abs(a-b)**2)/denom))


def fft(a):
    return np.fft.fft(a,axis=0,norm="ortho")


def measure(path):
    x=np.asarray(np.load(path,mmap_mode="r",allow_pickle=False),dtype=np.complex128)
    assert x.ndim==2 and x.shape[1]==512 and np.isfinite(x).all()
    n=len(x)
    full=fft(x);p=np.abs(full)**2;hann=np.hanning(n)[:,None]
    tapered=np.abs(fft(x*hann))**2
    stft,times=analyze(x);local=np.abs(stft)**2
    row_energy=np.mean(np.abs(x)**2,axis=1)
    outputs={}
    for delta in OFFSETS:
        y=np.roll(x,delta,axis=0)
        fy=fft(y);py=np.abs(fy)**2
        ramp=np.exp(-2j*np.pi*np.arange(n)*delta/n)[:,None]
        st,t=analyze(y);assert np.array_equal(t,times)
        local_y=np.abs(st)**2
        idx=np.flatnonzero((t>=delta+32)&(t+31<n))
        assert len(idx)>3
        record=dict(
            full_power_same_rd_bins=relative(p,py),
            full_complex_before_phase_correction=relative(full,fy),
            full_complex_after_analytic_phase_ramp=relative(full*ramp,fy),
            full_hann_power_same_rd_bins=relative(tapered,np.abs(fft(y*hann))**2),
            local_power_same_frame_interior=relative(local[idx],local_y[idx]),
            local_power_after_frame_shift_interior=relative(local[idx-delta//HOP],local_y[idx]),
            range_compressed_magnitude_at_same_pulse=relative(np.abs(x),np.abs(y)),
            pulse_energy_profile_same_index=relative(row_energy,np.mean(np.abs(y)**2,axis=1)),
            pulse_energy_profile_after_alignment=relative(np.roll(row_energy,delta),np.mean(np.abs(y)**2,axis=1)))
        assert record["full_power_same_rd_bins"]<1e-12
        assert record["full_complex_after_analytic_phase_ramp"]<2e-12
        assert record["local_power_after_frame_shift_interior"]<1e-12 and record["pulse_energy_profile_after_alignment"]<1e-12
        # Independent complex DFT at two specified physical array frequencies and ranges.
        kk=np.array([5,17]);cc=np.array([47,231])
        direct=np.exp(-2j*np.pi*kk[:,None]*np.arange(n)/n) @ y[:,cc]/np.sqrt(n)
        record["independent_direct_dft_relative"]=relative(fy[np.ix_(kk,cc)],direct)
        assert record["independent_direct_dft_relative"]<1e-10
        outputs[delta]=record
    return outputs


def describe(values):
    return dict(min=float(np.min(values)),median=float(np.median(values)),max=float(np.max(values)))


def main():
    _,sources=build()
    totals=defaultdict(lambda:defaultdict(list));dates={}
    for day in DAYS:
        daily=defaultdict(lambda:defaultdict(list))
        for (d,_),(_,path) in sources.items():
            if d!=day:continue
            for offset,res in measure(path).items():
                for k,v in res.items():
                    daily[offset][k].append(v)
                    totals[offset][k].append(v)
        dates[day]=dict(real_charts=sum(k[0]==day for k in sources),
                        by_offset={k:{m:describe(v) for m,v in group.items()} for k,group in daily.items()})
    out={k:{m:describe(v) for m,v in group.items()} for k,group in totals.items()}
    put(HERE/"shift_results.json",dict(charts=len(sources),dates=dates,combined=out,
        nominal_grid="all published native pulses x 512 author-resampled slant-range columns",
        norm="L2(change)/L2(reference), with fixed frequency and fixed range indices",
        local="64 point Hann windows every 16 pulses, comparing only interior frames with complete original and shifted support"))


if __name__=="__main__":
    main()
