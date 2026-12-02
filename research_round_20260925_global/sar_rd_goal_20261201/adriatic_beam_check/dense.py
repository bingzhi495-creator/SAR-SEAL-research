"""A sufficiently dense independent relative-scan check on a single fixed fast-time band."""
import json
import numpy as np
import zstandard
from beam import DEST,EARLIER,HERE,LIMIT,PRODUCT,circular,get,instrument,plan,read,write


def main():
    coarse=read(HERE/"admission.json")
    groups=sorted(int(x.name.split("_")[-1]) for x in EARLIER.glob("ordinary_*") if x.is_dir())
    stages=[];fresh=0
    for g in groups:
        z=plan(g)
        col=int(z["cols"][0])
        rows=np.arange(0,int(z["rows"][-1])+1)
        objects=[]
        for r in rows:
            name=f"tree_{r}.json"
            before=EARLIER/f"ordinary_{g}";here=DEST/str(g)
            p=before/name if (before/name).is_file() else here/name
            tree=json.loads(get(instrument.TREE+PRODUCT+f"/burst_{g}/echo/c/{r}?recursive=false&limit=100",p))
            entry,=[v for v in tree if v["type"]=="file" and v["path"].split("/")[-1]==str(col)]
            n=int(entry["size"]);name=f"ordinary_{r}_{col}.zst"
            path=before/name if (before/name).is_file() else here/name
            if r not in z["rows"] and before not in path.parents:
                fresh+=n
            objects.append((r,path,n))
        stages.append((z,objects,col))
    assert fresh+coarse["extra_bytes"]<=LIMIT
    write(HERE/"dense_admission.json",dict(extra_echo_bytes_after_coarse=fresh,cumulative_extra_bytes=fresh+coarse["extra_bytes"],
                                     cap=LIMIT,complete_rows=[len(v[1]) for v in stages]))
    results=[]
    for z,bodies,col in stages:
        g=z["g"];h,w=z["h"],z["w"]
        from beam import instrument_headers,measure
        ps=instrument_headers(g,int(bodies[-1][0])*h+64)
        t=np.asarray([((instrument.utc(ps[r*h])-measure.DAY).total_seconds()+(instrument.utc(ps[r*h+63])-measure.DAY).total_seconds())/2 for r,_,_ in bodies])
        delta=t-t[0]+z["dt"][0]
        f=z["ks"]*delta;prf=z["prf"]
        data=[];cohs=[]
        for r,path,n in bodies:
            blob=get(instrument.RESOLVE+PRODUCT+f"/burst_{g}/echo/c/{r}/{col}",path,size=n)
            raw=np.frombuffer(zstandard.ZstdDecompressor().decompress(blob,max_output_size=h*w*8),"<c8").reshape(h,w)[:64].astype("c16")
            assert np.isfinite(raw).all()
            win=np.hanning(64);weight=(win[:-1]*win[1:])[:,None]
            gamma=(weight*raw[:-1].conj()*raw[1:]).sum()
            coh=abs(gamma)/np.sqrt((weight*abs(raw[:-1])**2).sum()*(weight*abs(raw[1:])**2).sum())
            data.append(np.angle(gamma)*prf/(2*np.pi));cohs.append(coh)
        data=np.asarray(data)
        step=float(max(np.abs(np.diff(f)))/prf);assert step<.5
        moved=circular(np.diff(data),prf)/prf
        unwrapped=np.unwrap(data*2*np.pi/prf)*prf/(2*np.pi)
        slope,intercept=np.polyfit(delta,unwrapped,1)
        results.append(dict(swath=z["sw"],windows=len(data),prf_hz=prf,maximum_expected_step_fraction_prf=step,
                       empirical_steps_above_045_prf=int(sum(abs(moved)>.45)),median_lag1_coherence=float(np.median(cohs)),
                       model_slope_hz_per_s=float(z["ks"]),measured_relative_unwrapped_slope_hz_per_s=float(slope),
                       measured_model_slope_ratio=float(slope/z["ks"]),
                       intercept_after_unwrapping_hz_up_to_an_unknown_integer_PRF=float(intercept),
                       fit_median_abs_residual_hz=float(np.median(abs(unwrapped-(slope*delta+intercept)))),
                       median_abs_wrapped_error_original_hz=float(np.median(abs(circular(data-f,prf)))),
                       median_abs_wrapped_error_sign_reversed_hz=float(np.median(abs(circular(data+f,prf))))))
    write(HERE/"dense_scan.json",dict(results=results,absolute_unwrapped_doppler_verified=False,
          reason="Instrument timing and relative scan can be tested. A single PRF series independently admits addition of any integer PRF."))


if __name__=="__main__":
    main()
