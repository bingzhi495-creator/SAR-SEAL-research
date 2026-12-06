"""Test held-pulse phase and range gates on fixed 44A7 alarms with sparse official AIS."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import fftconvolve
from zstandard import ZstdDecompressor


HERE=Path(__file__).resolve().parent
PAST=HERE.parent/"baltic_44a7_group1_blind_water"
N=64
HALF=32
FREQ_NULL=(-8,8)
RADIUS=(120,200,240)
THRESHOLD=10**.8


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(value):
    raw=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return sha256(raw).hexdigest()


def commit(name,data):
    path=HERE/name
    if path.exists() and read(path)!=data:
        raise ValueError(f"Prior immutable output differs: {name}")
    path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")


def full_and_half_range(src,native,start,x,sizes):
    sy,sx=native["block_shape"]
    row,i=divmod(start,sy)
    chunks=[]
    receipts=[]
    for col in range(x,x+3):
        length=sizes[row,col]
        raw,proof=src.read(native["base"]+f"echo/c/{row}/{col}",length,class_="public_iw3_clean_echo")
        if proof["http"]!=200 or proof["bytes"]!=length or proof["sha256"]!=sha256(raw).hexdigest():
            raise ValueError("Publisher raw response is incomplete")
        clear=ZstdDecompressor().decompress(raw,max_output_size=8*sy*sx)
        a=np.frombuffer(clear,dtype="<c8").reshape(sy,sx)
        chunks.append(a[i:i+N,:min(sx,native["cols"]-col*sx)])
        receipts.append((row,col,length,proof["sha256"]))
    iq=np.hstack(chunks).astype(np.complex128)
    if iq.shape[0]!=N or not np.isfinite(iq).all() or not np.all(np.any(iq!=0,axis=1)):
        raise ValueError("Non-measured or invalid original pulse")
    t=np.arange(native["chirp"])/native["fs"]
    q=native["q"]
    tx=np.exp(2j*np.pi*(q["tx_pulse_start_freq"]*t+q["tx_ramp_rate"]*t*t/2))/np.sqrt(len(t))
    rc=fftconvolve(iq,tx[None,::-1].conj(),axes=1,mode="valid")
    checks=((0,0),(31,rc.shape[1]//2),(63,rc.shape[1]-1))
    e=max(abs(rc[a,b]-np.vdot(tx,iq[a,b:b+len(tx)])) for a,b in checks)
    taper=rc*np.hanning(N)[:,None]
    power=abs(np.fft.fftshift(np.fft.fft(taper,axis=0,norm="ortho"),axes=0))**2
    energy=np.sum(abs(taper)**2)
    errors=(float(e/np.max(abs(rc))),float(abs(np.sum(power)-energy)/energy))
    if max(errors)>1e-10:
        raise ValueError("Independent matched filter/Parseval validation failed")
    half_window=np.hanning(HALF)
    half_window/=half_window.sum()
    measured_halves=np.stack([rc[k:k+HALF]*half_window[:,None] for k in (0,HALF)])
    half_fft=np.fft.fftshift(np.fft.fft(measured_halves,n=N,axis=1),axes=1)
    measured_halves_energy=np.sum(abs(measured_halves)**2)
    half_err=abs(np.sum(abs(half_fft)**2)/N-measured_halves_energy)/measured_halves_energy
    if half_err>1e-12:
        raise ValueError("Independent held half Parseval check failed")
    phase=np.exp(-2j*np.pi*np.arange(-N//2,N//2)*HALF/N)
    half_fft[1]*=phase[:,None]
    return power,half_fft,receipts,errors,float(half_err)


def relative_score(power,f,r,context):
    candidates=r[...,None]+context
    q=power[f[...,None],candidates]
    denominator=np.partition(q,71,axis=-1)[...,71]
    if np.any(denominator<=0) or not np.isfinite(denominator).all():
        raise ValueError("Nonpositive measured same-frequency reference statistics")
    return power[f,r]/denominator


def held(halves,f,r,context,rshifts):
    p=np.abs(halves)**2
    result=[]
    for train,test in ((0,1),(1,0)):
        f_adj=np.broadcast_to((f+np.arange(-1,2))[:,None]%N,(3,3))
        r_adj=np.broadcast_to(r+np.arange(-1,2),(3,3))
        discovery=relative_score(p[train],f_adj,r_adj,context)
        i,j=np.unravel_index(np.argmax(discovery),discovery.shape)
        fv,rv=int(f_adj[i,j]),int(r_adj[i,j])
        offsets=np.asarray(rshifts)
        fs=np.broadcast_to(fv,offsets.shape)
        controls=relative_score(p[test],fs,rv+offsets,context)
        f_veto=(fv+np.asarray(FREQ_NULL))%N
        null=relative_score(p[test],f_veto,np.broadcast_to(rv,f_veto.shape),context)
        test_score=float(controls[offsets==0][0])
        dr=((fv-f+32)%64-32,rv-r)
        strength_phase=abs(halves[test,fv,rv])*abs(halves[train,fv,rv])
        if strength_phase<=0:
            raise ValueError("Held central complex coefficient is exactly zero")
        agreement=float((halves[test,fv,rv]*halves[train,fv,rv].conj()).real/strength_phase)
        rang=bool(test_score>=THRESHOLD and test_score>float(controls[offsets!=0].max()))
        freq=bool(test_score>float(null.max()))
        result.append(dict(discovery_bin_shift=dr,held_OS_db=float(10*np.log10(test_score)),
                           held_vs_range_dB=float(10*np.log10(test_score/controls[offsets!=0].max())),
                           held_vs_freq_dB=float(10*np.log10(test_score/null.max())),
                           agreement_cos=agreement,range_pass=rang,frequency_pass=freq))
    return result


def analytical_check(context,shifts):
    z=np.ones((2,64,320),dtype=complex)
    z[:,32,160]=10
    verdict=held(z,32,160,context,shifts)
    assert all(v["range_pass"] and v["frequency_pass"] and v["agreement_cos"]==1 for v in verdict)
    z[1,32,160]=3
    z[1,31,160]=11
    verdict=held(z,32,160,context,shifts)
    assert verdict[0]["discovery_bin_shift"]==(0,0)
    assert verdict[1]["discovery_bin_shift"]==(-1,0)
    assert verdict[0]["range_pass"] and not verdict[1]["range_pass"]


def branch_filters(calls,props):
    branches={k:[] for k in ("published_gate","held_both_range","held_both_range_and_frequency",
                             "held_either_range","held_both_frequency","held_both_phase_agreement")}
    for a in calls:
        fwd,rev=props[a[1:5]]
        for name,ok in (
            ("published_gate",True),
            ("held_both_range",fwd["range_pass"] and rev["range_pass"]),
            ("held_both_range_and_frequency",all(x["range_pass"] and x["frequency_pass"] for x in (fwd,rev))),
            ("held_either_range",fwd["range_pass"] or rev["range_pass"]),
            ("held_both_frequency",fwd["frequency_pass"] and rev["frequency_pass"]),
            ("held_both_phase_agreement",min(fwd["agreement_cos"],rev["agreement_cos"])>=np.sqrt(.5)),
        ):
            if ok:
                branches[name].append(a)
    return branches


def associate(search,prior,geo,src,native,domain,grid,origin,poly,archive,branches,earlier):
    refs,proof,_=prior["refs"](geo,src,{1:(native,{k:grid[k] for k in domain},origin,poly)},archive)
    if json.loads(json.dumps(proof))!=earlier["sparse_reference_source"]:
        raise ValueError("Independent official AIS cohort has changed")
    rows=refs[1]
    moving=np.array([i for i,r in enumerate(rows) if r[-1]>=prior["SPEED_KNOT"]],dtype=int)
    both={}
    for key,alarms in branches.items():
        d=np.full((len(rows),len(alarms)),np.inf)
        for i,(_,start,mid,bracket,_) in enumerate(rows):
            lo,hi,a,b=bracket
            e,n=search["WGS_LOCAL"].transform(*(a+(b-a)*(mid-lo)/(hi-lo)))
            for j,(_,g,s,_,_,x,y) in enumerate(alarms):
                if g==1 and start==s:
                    d[i,j]=np.hypot(e-x,n-y)
        both[key]=d
    analysis={}
    for radius in RADIUS:
        results={}
        for name,select in (("all",np.arange(len(rows))),("moving_at_least_1_kn",moving)):
            pairs={}
            for method,d in both.items():
                d0=d[select]
                rr,cc=linear_sum_assignment(np.where(d0<=radius,d0,1e9))
                pairs[method]={int(select[i]):int(j) for i,j in zip(rr,cc,strict=True) if d0[i,j]<=radius}
            original=pairs["published_gate"]
            cohort="all_reference_matches" if name=="all" else "moving_reference_matches"
            if len(original)!=earlier["blind_detector_associations"]["matched_gate"][cohort][str(radius)]:
                raise ValueError("Published baseline AIS pairing differs")
            results[name]={}
            for method,p in pairs.items():
                shared=set(p)&set(original)
                results[name][method]=dict(matches=len(p),same_identity=len(shared),
                    same_complete_alarm=sum(branches[method][p[i]]==branches["published_gate"][original[i]] for i in shared),
                    prior_ship_matches_lost=len(set(original)-set(p)),newly_associated_references=len(set(p)-set(original)))
        analysis[str(radius)]=results
    return dict(official_archive=proof,independent_strict_references=len(rows),moving_reference_count=len(moving),
                radii_result=analysis,formal_complete_truth_available=False)


def run(archive,chart):
    search=runpy.run_path(str(PAST/"study.py"))
    analytical_check(search["CONTEXT"],search["SHIFT"])
    nor=runpy.run_path(str(search["OLD"]))
    prior=runpy.run_path(str(search["EARLIER"]/"study.py"))
    plan,original,earlier=(read(PAST/x) for x in ("prelock.json","blind.json","ais.json"))
    geo,src,native,prod,poly,grid,origin,sizes,_,_=search["admission"](prior,chart)
    native_support=search["native_support"](geo,native,prod,grid,origin,nor["LOS_SPEED"])
    (x,domain,component,starts,objects),_=search["stripe"](native,native_support,sizes)
    hashed=search["fingerprint"]
    if (plan["frozen_domain_sha256"]!=hashed(sorted(domain.items()))
        or plan["largest_connected_component_sha256"]!=hashed(sorted(component))
        or plan["chosen_fast_chunk_columns"]!=list(range(x,x+3))
        or plan["exact_objects"]!=[list(v) for v in sorted((a,b,sizes[a,b]) for a,b in objects)]):
        raise ValueError("Prior source-independent water geometry has changed")
    lock=dict(original_blind_fingerprint=fingerprint(original),physical_water_hash=plan["frozen_domain_sha256"],
        half_indices=[[0,32],[32,64]],fixed_64_fft_sample_size=64,range_peak_threshold_db=8.,
        range_training_samples=96,range_training_order=72,half_discovery_neighborhood=[3,3],
        range_guard_shifts=search["SHIFT"],frequency_null_bins=list(FREQ_NULL),radii_m=list(RADIUS),
        original_alarms_may_have_used_both_halves=True,post_hoc_threshold_changes_allowed=False,
        planned_compressed_echo_bytes=sum(sizes[q] for q in objects),planned_objects=len(objects),
        locked_before_ordinary_waveform_or_AIS_read=True)
    if lock["planned_compressed_echo_bytes"]!=original["compressed_echo_bytes"] or len(objects)!=39:
        raise ValueError("Public measured object bound diverges")
    lock=json.loads(json.dumps(lock))
    commit("lock.json",lock)
    print("Geometry and new branch locked",lock["planned_compressed_echo_bytes"],flush=True)
    bas,gate,records,props=[],[],[],{}
    by_window={}
    half_errors=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks={s:pool.submit(full_and_half_range,src,native,s,x,sizes) for s in starts}
        for s,future in tasks.items():
            full,halves,pieces,err,e_half=future.result()
            a,b,w=search["row_values"](nor,x,s,full,domain,native)
            bas+=a
            gate+=b
            records+=pieces
            half_errors.append(e_half)
            by_window[s]=dict(w,original_alarms_before_NMS=len(a),range_control_before_NMS=len(b),
                              direct_FFT_error=err)
            for row in b:
                k=row[1:5]
                if k not in props:
                    props[k]=held(halves,row[3],row[4]-x*native["block_shape"][1],search["CONTEXT"],search["SHIFT"])
    a,raw_stats=nor["dedup"](bas)
    b,gate_stats=nor["dedup"](gate)
    if (original["measured_Wave_objects"]!=[list(v) for v in sorted(records)] or
        original["blind_alarm_sha256"]!=hashed((a,b)) or
        raw_stats!=original["baseline_original"] or gate_stats!=original["with_8dB_matched_range_gate"] or
        original["stats_per_window"]!=json.loads(json.dumps(by_window))):
        raise ValueError("Original detector rows or waveform statistics did not reproduce exactly")
    branches=branch_filters(b,props)
    blind=dict(lock_fingerprint=fingerprint(lock), original_exact_alarm_and_echo_replay=True,
               fixed_water_km2=len(domain)/16,branch_counts={k:len(v) for k,v in branches.items()},
               branch_fingerprints={k:fingerprint(v) for k,v in branches.items()},
               max_half_parseval_relative_error=max(half_errors),official_AIS_already_open_when_blind_saved=False,
               raw_or_candidate_positions_written=False)
    commit("blind.json",blind)
    print("Blind held branch counts",blind["branch_counts"],flush=True)
    matches=associate(search,prior,geo,src,native,domain,grid,origin,poly,archive,branches,earlier)
    result=dict(blind_fingerprint=fingerprint(blind),**matches,
                precision=None,recall=None,false_alarm_density=None)
    result=json.loads(json.dumps(result))
    commit("results.json",result)
    print("Independent sparse truth at 240 m",result["radii_result"]["240"],flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("chart",type=Path)
    args=parser.parse_args()
    run(args.archive,args.chart)

