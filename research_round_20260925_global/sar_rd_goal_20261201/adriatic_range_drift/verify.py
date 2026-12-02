"""Verify the new held-range result from the first angular moment of a power spectrum."""
import json
import math
import numpy as np
import zstandard
from experiment import EARLIER,DEST,HERE,PRODUCT,WORK,read,packets,observe,instrument,circular


def main():
    p=read(HERE/"results.json")
    g,=[int(x.name.split("_")[-1]) for x in EARLIER.glob("ordinary_*") if packets(int(x.name.split("_")[-1]))[0]["swath_number"]==11]
    d=read(WORK/PRODUCT/f"shape{g}.json");nr,nc=d["shape"];h,w=d["chunk_grid"]["configuration"]["chunk_shape"]
    clock=packets(g);prf=1/clock[0]["pri"]
    rows=list(range((nr-64)//h+1))
    test=set(np.rint(np.linspace(0,rows[-1],7)).astype(int))
    alpha=2*np.pi*np.arange(64)/64
    freq=[];times=[];diffs=[]
    for r in rows:
        col=int((2*nc/3 if r in test else nc/3)//w)
        name=f"ordinary_{r}_{col}.zst"
        file,=[dir/name for dir in (EARLIER/f"ordinary_{g}",DEST/str(g)) if (dir/name).exists()]
        x=np.frombuffer(zstandard.ZstdDecompressor().decompress(file.read_bytes(),max_output_size=h*w*8),"<c8").reshape(h,w)[:64]
        power=(abs(np.fft.fft(x*np.hanning(64)[:,None],axis=0))**2).sum(1)
        value=prf/(2*np.pi)*math.atan2(power@np.sin(alpha),power@np.cos(alpha))
        observed=observe(g,r,col,h,w,prf)[0]
        diffs.append(abs(circular(value-observed,prf)))
        freq.append(value)
        a=(instrument.utc(clock[r*h])-instrument.utc(clock[0])).total_seconds()
        b=(instrument.utc(clock[r*h+63])-instrument.utc(clock[0])).total_seconds()
        times.append((a+b-(nr-1)/prf)/2)
    times=np.array(times);freq=np.array(freq)
    test=np.array([r in test for r in rows])
    residual=circular(freq-p["official_scan_rate_Hz_s"]*times,prf)
    x,y=times[~test],residual[~test]
    y=circular(y-np.median(y),prf)+np.median(y)
    slope=((x-x.mean())*(y-y.mean())).sum()/((x-x.mean())**2).sum()
    bias=y.mean()-slope*x.mean()
    err=abs(circular(residual[test]-(bias+slope*times[test]),prf))
    assert max(diffs)<1e-7
    assert abs(np.median(err)-p["full_band"]["test"]["relative_line"]["median_abs_Hz"])<1e-6
    q=dict(actual_independent_spectral_phase_windows=len(rows),range_time_disjoint=True,
        max_lag1_vs_FFT_moment_frequency_difference_Hz=float(max(diffs)),
        independent_held_median_absolute_error_Hz=float(np.median(err)),
        separate_training_centered_covariance_slope_Hz_per_s=float(slope))
    (HERE/"verification.json").write_text(json.dumps(q,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
