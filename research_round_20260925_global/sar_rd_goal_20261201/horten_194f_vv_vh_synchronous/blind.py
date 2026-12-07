"""Compare co-frequency dual-pol and matched controls on an already registered blind sea grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from requests import RequestException
from scipy.signal import fftconvolve

from pair import acquire, pinned, LOCK_SHA, SCIENCE_SHA, StreamError


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
B = runpy.run_path(str(ROOT/"horten_dec07_194f_140336_blind_water"/"study.py"))
A = B["ADMISSION"]
W = B["W"]
C = W.C
DECODE = W.W["DECODER"]
P = W.W["P"]
F = B["F"]
ARMS = ("main","tail")
MODES = ("vh","vv","synchronous","vv_plus_3","vv_minus_3")


def decode(raw, pol, channel, carried):
    if pol=="vh":
        return W.W["decode"](*raw,carried)
    rows, payload = DECODE["envelopes"](raw[0])
    inv = lambda field:DECODE["invariant"](rows,field)
    if (inv(C.RX_CHAN_ID_FIELD_NAME),inv(C.SWATH_NUM_FIELD_NAME),inv(C.SIGNAL_TYPE_FIELD_NAME),
        inv(C.BAQ_MODE_FIELD_NAME),inv(C.ERROR_FLAG_FIELD_NAME))!=(0,12,0,12,0):
        raise ValueError("VV data flags do not match the audited IW3 sample")
    q=inv(C.NUM_QUADS_FIELD_NAME)
    decoder=DECODE["decoder"]
    iq=np.asarray(decoder.decode_batched_fdbaq_packets(payload,q),dtype=np.complex128)
    check=np.asarray([decoder.decode_single_fdbaq_packet(b,q) for b in payload])
    if not np.array_equal(iq,check) or iq.shape!=(32,2*q) or not np.isfinite(iq).all():
        raise ValueError("Independent packetwise check failed")
    fs=DECODE["range_dec_to_sample_rate"](inv(C.RANGE_DEC_FIELD_NAME))
    n=round(fs*inv(C.TX_PULSE_LEN_FIELD_NAME))
    t=np.arange(n)/fs
    f,k=inv(C.TX_PULSE_START_FREQ_FIELD_NAME),inv(C.TX_RAMP_RATE_FIELD_NAME)
    pulse=np.exp(2j*np.pi*(f*t+.5*k*t**2))/np.sqrt(n)
    iq=fftconvolve(iq,pulse[None,::-1].conj(),mode="valid",axes=1)
    if iq.shape!=channel[0].shape or not np.isfinite(iq).all():
        raise ValueError("Matched VV compression differs in support from VH")
    return iq,channel[1],channel[2],channel[3]


def frequency_scores(iq,track,r,carrier):
    meth=W.METHOD
    coordinates=track[:,None]+B["L"][None,:]
    spec=[meth["remove_geometry_phase"](meth["interpolate_track"](iq,coordinates+i),r,B["C"]/carrier)
          for i in (0,*B["R"])]
    power=np.asarray([np.mean(abs(x)**2,axis=1) for x in spec])
    bands=np.lib.stride_tricks.sliding_window_view(power,3,axis=1).mean(axis=2)
    j=16+F-1
    target=bands[0,j]
    same=bands[1:,j]
    far=bands[0,np.vstack((j-4,j+4))]
    if min(target.min(),same.min(),far.min())<=0:
        raise ValueError("Zero power in fixed score")
    hard=10*np.log10(target/np.maximum(np.max(same,axis=0),np.max(far,axis=0)))
    medium=10*np.log10(target/np.median(same,axis=0))
    return hard,medium


def reductions(traces):
    h,v=(np.asarray(traces[pol]) for pol in ("vh","vv"))
    raw={"vh":h,"vv":v}
    for k,shift in (("synchronous",0),("vv_plus_3",3),("vv_minus_3",-3)):
        raw[k]=np.minimum(h,np.roll(v,-shift,axis=2))
    result={}
    for mode,z in raw.items():
        j=np.argmax(z[:,0,:],axis=1)
        i=np.arange(len(j))
        result[mode]=np.column_stack((z[i,0,j],z[i,1,j]))
    return result


def candidates(scores, rows, index):
    """Select the fixed two gates and the unthresholded order on one blind domain."""
    chosen, pre_merge = {}, {}
    indices = [int(i) for i in index]
    for mode, values in scores.items():
        broad = [(i, values[i, 0]) for i in indices if values[i, 0] > 0]
        strict = [(i, value) for i, value in broad if values[i, 1] >= 8]
        ranked = [(i, values[i, 0]) for i in indices]
        chosen[mode] = {
            "fixed_8db": B["suppressed"](strict, rows),
            "six_only": B["suppressed"](broad, rows),
            "ranked": B["suppressed"](ranked, rows),
        }
        pre_merge[mode] = len(strict), len(broad)
    return chosen, pre_merge


def select(scores, rows, index):
    """Select the existing gates and one blind common VH-based candidate count."""
    chosen, _ = candidates(scores, rows, index)
    budget = len(chosen["vh"]["fixed_8db"])
    return {
        mode: {"fixed_8db": item["fixed_8db"], "six_only": item["six_only"],
               "top_at_vh_fixed_8db": item["ranked"][:budget]}
        for mode, item in chosen.items()
    }


def branch_counts(scores, rows, index):
    chosen, pre_merge = candidates(scores, rows, index)
    counts = {mode: {"fixed_8db_pre_merge": pre_merge[mode][0],
                     "fixed_8db_post_merge": len(item["fixed_8db"]),
                     "six_only_pre_merge": pre_merge[mode][1],
                     "six_only_post_merge": len(item["six_only"])}
              for mode, item in chosen.items()}
    alerts = {mode: item["fixed_8db"] for mode, item in chosen.items()}
    common_budget = min(map(len, alerts.values()))
    equal = {mode: item["ranked"][:common_budget] for mode, item in chosen.items()}

    def overlaps(group):
        return {mode: len(set(group["synchronous"]) & set(group[mode]))
                for mode in MODES if mode != "synchronous"}

    return {"threshold_counts": counts, "fixed_8db_shared_centres_vs_synchronous": overlaps(alerts),
            "equal_budget": common_budget, "equal_budget_shared_centres_vs_synchronous": overlaps(equal)}


def read_transient_endpoint(operation, *args):
    for attempt in range(3):
        try:
            return operation(*args)
        except (RequestException, StreamError):
            if attempt == 2:
                raise


def run(output=None, pairs_output=None, consumer=None):
    with ThreadPoolExecutor(4) as pool:
        focal=pool.submit(read_transient_endpoint, A.read_focused)
        cat=pool.submit(read_transient_endpoint, A.catalogues)
        antenna=pool.submit(read_transient_endpoint, B["GEOMETRY"].auxiliary_names)
        coverage, catalogue, _ = cat.result()
        water,base=read_transient_endpoint(B["fixed_water"], coverage)
        root,charts,_=focal.result()
        beam=antenna.result()
        paired, waves=acquire()
        if pairs_output:
            with pairs_output.open("x",encoding="utf-8") as f:
                f.write(json.dumps(paired,sort_keys=True,indent=2,allow_nan=False)+"\n")
        if paired.get("total_complete_synchronous_pairs")!=64:
            raise ValueError("Full fixed dual-polarisation coupling did not pass; blind science withheld")
        print("Verified original same-pulse pairs",paired["total_complete_synchronous_pairs"],flush=True)
    lock=pinned("window_lock.json",LOCK_SHA)
    last=pinned("results.json",SCIENCE_SHA)
    orbit=B["GEOMETRY"].build_orbit(root,B["G"]["EPOCH"])
    clocks={a:waves[a,"vh"][1] for a in ARMS}
    m,b=B["static_support"](np.array([(r[0],r[1]) for r in base]),lock,root,beam,orbit,clocks)
    rows=[r for r,ok in zip(base,m,strict=True) if ok]
    domains={"common_range":np.arange(len(rows)),"robust_main_3db":np.flatnonzero(b[m])}
    if [len(v) for v in domains.values()]!=[739,100]:
        raise ValueError("The completed previous VH search geometry did not reproduce exactly")
    h=lock["sweep"]
    bridge={"native":{"range_header":{"rank":h["expected_native_rank"],"quads":h["input_native_quadratures"],
            "decimation":h["expected_native_decimation"],"pri_code":round(h["native_pri_s"]*B["G"]["F_REF"]),
            "swst_code":h["native_swst_code"]}},
            "geometry":{"chirp_samples":2*h["input_native_quadratures"]-lock["predicted_range_compressed_column_count"]+1}}
    existing=ROOT/"horten_dec07_194f_140336_blind_water"/"results.json"
    prev=json.loads(existing.read_bytes())
    echoes={}
    coordinates=np.asarray([(r[0],r[1]) for r in rows])
    lon,lat=B["TO_GEO"].transform(coordinates[:,0],coordinates[:,1])
    xyz=np.column_stack(B["G"]["TRANSFORM"].transform(lon,lat,np.zeros(len(lon))))
    for arm in ARMS:
        vh=decode(waves[arm,"vh"],"vh",None,bridge)
        vv=decode(waves[arm,"vv"],"vv",vh,bridge)
        for origin,offset in lock["origins_m"].items():
            traces={"vh":[],"vv":[]}
            for point in xyz:
                r=P["two_way"](np.broadcast_to(point,(32,3)),vh[2],orbit)
                col=(r-offset)/vh[3]["range_spacing_m"]
                for pol,q in (("vh",vh),("vv",vv)):
                    traces[pol].append(frequency_scores(q[0],col,r,last["carrier_hz"]))
            echoes[arm,origin]=reductions(traces)
    results={}
    for scope,ix in domains.items():
        results[scope]={}
        key="common_range" if scope=="common_range" else "inside_robust_main_3db"
        for arm in ARMS:
            results[scope][arm]={}
            for name in lock["origins_m"]:
                n=branch_counts(echoes[arm,name],rows,ix)
                verified=prev["blind_counts"][key][name]
                assert n["threshold_counts"]["vh"]["fixed_8db_post_merge"]==verified["six_with_8db"]["post_merge_counts"][arm]
                assert n["threshold_counts"]["vh"]["six_only_post_merge"]==verified["six_only"]["post_merge_counts"][arm]
                results[scope][arm][name]=n
    result={"paired_provenance":paired,"published_vh_single_channel_counts_reproduced":True,
            "blind_grids":{k:len(v) for k,v in domains.items()},"waveform_decoding":"batch and single packet agree in each arm",
            "blind_paired_output":results,"AIS_or_label_rows_read":0,"formal_independent_water_km2":0}
    if output:
        with output.open("x",encoding="utf-8") as f:
            f.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
        print(json.dumps(results,sort_keys=True),flush=True)
    if consumer:
        consumer(result, rows, domains, echoes, (coverage, catalogue, charts, water, lock))
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--pairs-output",type=Path)
    opt=cli.parse_args()
    run(opt.output,opt.pairs_output)

