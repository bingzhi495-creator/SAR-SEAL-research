"""Evaluate fixed-stationary phase on Borneo raw pulses disjoint from selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.signal import fftconvolve


HERE = Path(__file__).resolve().parent
ANCESTOR = HERE.parent / "borneo_disjoint_facility_echo"
REPLAY = runpy.run_path(str(ANCESTOR / "repeat.py"))
old = REPLAY["old"]
CAP = 3_000_000
HALF = old.COUNT // 2
WRONG = (-8, 8)
METRICS = ("held_facility_over_water_db", "held_facility_over_two_wrong_phases_db",
           "held_facility_coherence_fraction_over_water_db",
           "held_facility_over_water_phase_agreement",
           "held_facility_over_water_incoherent_db")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",",":"),
                                     allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(name, value):
    path = HERE / name
    if path.exists() and read(path) != value:
        raise ValueError(f"Public source replay changed {name}")
    path.write_text(json.dumps(value, sort_keys=True, indent=2,allow_nan=False)+"\n",encoding="utf-8")


def raw_range_product(g,row,expected):
    pieces=[]
    receipt=[]
    rows,cols=g["chunk_shape"]
    with old.source.Reader() as reader:
        for col,cost in row["stock"].items():
            url=g["echo"]+f"echo/c/{row['row']}/{col}"
            payload,record=reader.fetch(url,cost,exact=cost)
            if record["sha256"] != expected[col]:
                raise ValueError("Waveform SHA disagreement with previous official replay")
            q=old.zstandard.ZstdDecompressor().decompress(payload,max_output_size=8*rows*cols)
            pieces.append(np.frombuffer(q,dtype="<c8").reshape(rows,cols))
            receipt.append(dict(column=col,bytes=record["body_bytes"],sha256=record["sha256"]))
    local=row["start"]%rows
    raw=np.hstack(pieces)[local:local+old.COUNT].astype(np.complex128)
    if raw.shape[0] != old.COUNT or not np.isfinite(raw).all() or not raw.real.any() or not raw.imag.any():
        raise ValueError("Incomplete or invalid public waveform")
    t=np.arange(g["chirp"])/g["fs"]
    param=g["first"]
    tx=np.exp(2j*np.pi*(param["tx_pulse_start_freq"]*t+.5*param["tx_ramp_rate"]*t**2))/np.sqrt(g["chirp"])
    rc=fftconvolve(raw,tx[::-1].conj()[None,:],mode="valid")
    direct=[abs(rc[i,j]-np.vdot(tx,raw[i,j:j+g["chirp"]]))/np.max(abs(rc))
            for i,j in ((0,0),(17,11),(old.COUNT-1,rc.shape[1]-1))]
    if max(direct)>2e-12:
        raise ValueError("Matched filter and independent direct complex product disagree")
    return rc,dict(objects=receipt,raw_shape=list(raw.shape),direct_error=max(direct))


def traces(g,row,rc):
    cols=g["chunk_shape"][1]
    for site,(lag,fd,_,_,_) in sorted(row["support"].items()):
        bins=lag[:,:,None]-row["columns"][0]*cols+np.arange(-old.SEARCH,old.SEARCH+1)
        floor=np.floor(bins).astype(int)
        if floor.min()<0 or floor.max()+1>=rc.shape[1]:
            raise ValueError("Geometry uses samples outside the bound waveform")
        raw=rc[np.arange(old.COUNT)[None,:,None],floor]*(1-bins+floor)+rc[np.arange(old.COUNT)[None,:,None],floor+1]*(bins-floor)
        phase=np.pad(np.cumsum((fd[:,1:]+fd[:,:-1])*.5*g["pri"],axis=1),((0,0),(1,0)))
        yield site, raw*np.exp(-2j*np.pi*phase[:,:,None])


def phase_from_independent_half(corrected):
    hann=np.hanning(HALF)
    hann/=hann.sum()
    indices=(np.arange(HALF),np.arange(HALF,old.COUNT))
    each=[]
    for discovery,held in (indices,indices[::-1]):
        discovery_vis=(corrected[:,discovery,:]*hann[None,:,None]).sum(axis=1)
        which=np.abs(discovery_vis).argmax(axis=1)
        train=discovery_vis[np.arange(len(which)),which]
        observations=corrected[np.arange(len(which))[:,None],held[None,:],which[:,None]]
        test=(observations*hann).sum(axis=1)
        energy=((abs(observations)**2)*hann).sum(axis=1)
        wrong=np.array([abs((observations*hann*np.exp(-2j*np.pi*j*held/old.COUNT)).sum(axis=1))**2
                        for j in WRONG])
        if min(np.min(energy),np.min(np.abs(test)),np.min(np.abs(train)),np.min(wrong))<=0:
            raise ValueError("Test has no finite positive evidence")
        coh=abs(test)**2
        agree=(test*train.conj()).real/(abs(test)*abs(train))
        def db(x,y):
            return float(10*np.log10(x/y))
        each.append([db(coh[0],np.median(coh[1:])),db(coh[0],wrong[:,0].max()),
                     db(coh[0]/energy[0],np.median((coh/energy)[1:])),
                     float(agree[0]-np.median(agree[1:])),db(energy[0],np.median(energy[1:]))])
    return each


def analytical_check():
    q=np.exp(2j*np.pi*.13*np.arange(old.COUNT))
    constant=np.ones(old.COUNT)
    evidence=np.zeros((3,old.COUNT,5),complex)
    evidence[0]=np.c_[q*.5,q,constant*3,q*.5,q*.1]
    evidence[1]=np.c_[q,constant*.2+q*.5,q*.2,q*.1,q*.1]
    evidence[2]=np.c_[q*.5,q,constant*.5+q*.5,q*.1,q*.1]
    result=np.asarray(phase_from_independent_half(evidence))
    if not np.all(result[:,:3] > 0):
        raise ValueError("Held-phase positive analytic witness failed")
    rescaled=np.asarray(phase_from_independent_half(evidence*(2+3j)))
    if not np.allclose(result,rescaled,atol=1e-12):
        raise ValueError("Common gain or phase altered held pair results")
    swapped=evidence.copy()
    swapped[0,HALF:,2]*=-1
    flip=np.asarray(phase_from_independent_half(swapped))
    if not np.allclose(result[:,:3],flip[:,:3],atol=1e-12) or not np.allclose(result[:,3]-flip[:,3],2):
        raise ValueError("Half phase reversal did not selectively affect predicted phase agreement")


def figures(rows):
    a=np.array(rows)
    return {metric:dict(min_median_max=np.quantile(a[...,i],[0,.5,1]).tolist(),
                        positive_directions=int(np.count_nonzero(a[...,i]>0)),
                        sites_positive_in_both_directions=int(np.count_nonzero((a[...,i]>0).all(axis=-1))))
            for i,metric in enumerate(METRICS)}


def study(ocean):
    analytical_check()
    geos,baseline,band,_,chart=REPLAY["fixed_geometry"](ocean)
    wanted,choice=REPLAY["candidates"](baseline,geos,band)
    by={g["group"]:g for g in geos}
    earlier=read(ANCESTOR/"receipt.json")
    archived=earlier["old_waveform_receipts"]+earlier["new_waveform_receipts"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        verified=list(pool.map(lambda r:old.prove_row(by[r["g"]],r,band),baseline+wanted))
    objects=0
    actual_bytes=0
    windows=[]
    for q,published in zip(verified,archived,strict=True):
        if [q["g"],q["row"]] != [published["group"],published["row"]]:
            raise ValueError("Previous nonoverlapping held window declined")
        expected={x["column"]:[x["body_bytes"],x["sha256"]] for x in published["chunks"]}
        if q["stock"] != {k:z[0] for k,z in expected.items()}:
            raise ValueError("Previous public object budget differs")
        windows.append(dict(group=q["g"],row=q["row"],start_pulse_index=q["start"],
                            pulse_utc=q["verified"]["pulse_utc"],sites=len(q["pairs"]),
                            expected_chunks={str(k):v for k,v in expected.items()},
                            nominal_pointing_facility_count_by_offset=q["verified"]["facility_counts_by_offset_per_same_window"]))
        objects+=len(expected)
        actual_bytes+=sum(q["stock"].values())
    if actual_bytes>CAP or len(verified)!=4 or sum(len(q["pairs"]) for q in verified)!=8:
        raise ValueError("Registered window, facility set, or byte cap differs")
    protocol=dict(parent_receipt_fingerprint=digest(earlier),historical_chart_sha256=chart["sha256"],
                  windows=windows,usable_facilities=choice["selected_disjoint_facility_pairs"],
                  pulse_halves=[[0,HALF],[HALF,old.COUNT]], held_search_halfwidth=0,
                  discovery_search_halfwidth_native_samples=old.SEARCH,
                  two_wrong_phase_bins=list(WRONG), compressed_echo_bytes=actual_bytes,
                  compressed_echo_object_count=objects,echo_cap_bytes=CAP,
                  fixed_nominal_pointing=True)
    save("lock.json",protocol)
    evidence={"original":{},"other_group_disjoint":{}}
    receipts=[]
    for j,(q,w) in enumerate(zip(verified,windows,strict=True)):
        g=by[q["g"]]
        expected={int(c):z[1] for c,z in w["expected_chunks"].items()}
        rc,proof=raw_range_product(g,q,expected)
        receipts.append(dict(group=q["g"],row=q["row"],**proof))
        key="original" if j<len(baseline) else "other_group_disjoint"
        for site,trace in traces(g,q,rc):
            if site in evidence[key]:
                raise ValueError("Repeated facility within one window family")
            evidence[key][site]=phase_from_independent_half(trace)
    if evidence["original"].keys()!=evidence["other_group_disjoint"].keys():
        raise ValueError("Previous four identical facility-water pairs do not match")
    n=list(sorted(evidence["original"]))
    a=np.array([evidence["original"][i] for i in n])
    b=np.array([evidence["other_group_disjoint"][i] for i in n])
    old_chart_only = {
        k:int(np.count_nonzero((a[...,i]>0).all(axis=1)&(b[...,i]>0).all(axis=1)))
        for i,k in enumerate(METRICS)
    }
    return dict(lock_fingerprint=digest(protocol), tested_facilities=len(n), tested_water_positions=len(n)*2,
                original_apertures=figures(a),disjoint_apertures=figures(b),
                facility_pairs_positive_in_all_four_held_directions=old_chart_only,
                acquisition_status_of_facilities_independently_verified=False,
                water_vessel_absence_independently_verified=False, independent_acquisitions=1,
                stored_target_coordinates_or_raw_iq=False, native_held_wave_receipts=receipts,
                precision=None,recall=None,false_alarm_density=None)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("ocean",type=Path)
    args=ap.parse_args()
    output=study(args.ocean)
    save("results.json",output)
    print(json.dumps({k:v for k,v in output.items() if "receipts" not in k},indent=2),flush=True)

