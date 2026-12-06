"""Reproduce the fixed group-27 blind scan and measure disjoint-half RD morphology."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import box
from shapely.ops import unary_union


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ORIGINAL = BASE / "denmark_0674b9_group27_blind_rd"
ASSOC = BASE / "denmark_0674b9_group27_ais_sensitivity"
HANN = np.hanning(64).astype(np.float32)
FOURIER = np.exp(-2j*np.pi*(np.arange(64)[:,None]-32)*np.arange(64)[None,:]/64)
BANK = np.r_[np.arange(-48,-17,6),np.arange(18,49,6)]
SHAM = np.repeat([-8,8],6)
PHASE = np.sqrt(.5)


def sha(data):
    return sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def save(name,value):
    p=HERE/name
    body=encode(value)
    if p.exists() and p.read_bytes()!=body:
        raise ValueError(f"Immutable saved receipt differs: {name}")
    if not p.exists():
        p.write_bytes(body)
    return sha(body)


def phase_metrics(rc,f,r):
    anchor = rc[:,r]*HANN
    lanes = rc[:,r+BANK]*HANN[:,None]
    central=[]; background=[]; offset=[]; coeff=[]
    for sl in (slice(0,32),slice(32,64)):
        a=FOURIER[f,sl]@anchor[sl]
        coherent=FOURIER[f,sl]@lanes[sl]
        wrong=np.sum(FOURIER[(f+SHAM)%64,sl]*lanes[sl].T,axis=1)
        coeff.append(a)
        central.append(abs(a)**2)
        background.append(np.quantile(abs(coherent)**2,.75))
        offset.append(np.quantile(abs(wrong)**2,.75))
    if not all(np.isfinite(x) and x>0 for x in background+offset):
        raise ValueError("Missing matched positive background in both independent pulse subsets")
    a,b=coeff
    fft=np.fft.fftshift(np.fft.fft(anchor))[f]
    eps=float(abs(a+b-fft)/max(abs(fft),1.))
    if eps>1e-9:
        raise ValueError("The disjoint halves do not reconstruct the measured full Hann coefficient")
    coherence=float(2*(a*np.conj(b)).real/max(np.sum(central),np.finfo(float).tiny))
    return (float(np.min(np.array(background)/offset)),float(np.min(np.array(central)/background)),coherence,eps)


def banddelta(a,b):
    return np.minimum(abs(a-b),64-abs(a-b))


def best_near_metrics(bounds,ratios,detector,found):
    below={}
    threshold=lru_cache(None)(detector["multiplier"])
    exclude={(q[3],q[4]) for q in found}
    for l,h,a,b in bounds:
        freqs=np.arange(a,b+1)%64
        section=ratios[np.ix_(freqs,np.arange(l,h+1))]
        i,j=np.unravel_index(np.argmax(section),section.shape)
        score=float(section[i,j]/threshold(section.size))
        f,r=int(freqs[i]),int(l+j)
        if not .65<=score<=1 or any(abs(r-r0)<12 and banddelta(f,f0)<3 for f0,r0 in exclude):
            continue
        below[f,r]=max(below.get((f,r),0.),score)
    return below


def describe(matrix):
    m=np.array(matrix,dtype=float).reshape(-1,4)
    b=m[:,0]>=2
    c=m[:,1]>=2
    clean=dict(n=len(m),same_doppler_strip_both_halves=int(b.sum()),
               range_local_both_halves=int(c.sum()),same_bin_phase_consistency_pass=int((m[:,2]>=PHASE).sum()),
               joint_classes={"strip_and_locally_bright":int((b&c).sum()),
                              "strip_without_local_twofold":int((b&~c).sum()),
                              "local_twofold_without_strip":int((~b&c).sum()),
                              "neither":int((~b&~c).sum())})
    if len(m):
        clean["dB_minimum_over_two_halves_q10_50_90"]={
            k:np.quantile(10*np.log10(np.maximum(m[:,j],np.finfo(float).tiny)),[.1,.5,.9]).tolist()
            for j,k in enumerate(("same_frequency_strip_vs_displaced_frequency","center_vs_same_frequency_strip"))}
        clean["max_half_reconstruction_error"]=float(m[:,3].max())
    return clean


def diagnostics(alerts, measured):
    control=[]; paired=[]; all_rows=[]; adjacent=[]; windows=[]
    for s,d in measured.items():
        found,sub,metrics=d
        case=[(int(r[3]),int(r[4])) for r in alerts if r[2]==s]
        all_rows.extend(metrics[k] for k in case)
        a=np.asarray(case).reshape(-1,2)
        c=np.asarray(sorted(sub)).reshape(-1,2)
        if len(a) and len(c):
            df=banddelta(a[:,0,None],c[:,0])
            dr=abs(a[:,1,None]-c[:,1])
            allowed=(df<=8)&(dr<=144)
            row,col=linear_sum_assignment(np.where(allowed,dr+16*df,1e9))
            picks=[(i,j) for i,j in zip(row,col,strict=True) if allowed[i,j]]
        else:
            picks=[]
        for i,j in picks:
            paired.append(metrics[case[i]])
            control.append(metrics[tuple(c[j])])
            adjacent.append((int(df[i,j]),int(dr[i,j])))
        windows.append(dict(row=s,alerts=len(case),eligible_near_threshold=len(sub),matched=len(picks)))
    proof=dict(fixed_alert_shapes=describe(all_rows),paired_alert_shapes=describe(paired),
               paired_same_window_near_threshold_shapes=describe(control),per_window=windows,
               unpaired_alerts=len(all_rows)-len(paired), all_scores_computed_before_AIS=True,
               alert_or_reference_identity_or_coordinates_written=False)
    if adjacent:
        proof["paired_coordinate_differences_medians_raw_bins"]=np.median(adjacent,axis=0).tolist()
        proof["paired_joint_disagreements"]={}
        for i,key in enumerate(("same_doppler_strip","range_local")):
            a=np.asarray(paired)[:,i]>=2
            c=np.asarray(control)[:,i]>=2
            proof["paired_joint_disagreements"][key]=dict(alert_only=int((a&~c).sum()),
                        comparison_only=int((~a&c).sum()),both=int((a&c).sum()),neither=int((~a&~c).sum()))
    return proof


def execute(chart,archive):
    old=runpy.run_path(str(ORIGINAL/"study.py"))
    references=runpy.run_path(str(ASSOC/"study.py"))
    real_scan_way=old["scan_way"]
    original=old["run"].__globals__
    before=ORIGINAL/"blind.json"
    frozen=references["BLIND_SHA"]
    if sha(before.read_bytes())!=frozen:
        raise ValueError("Original blind receipt changed")
    blind=json.loads(before.read_bytes())
    pre=save("lock.json",dict(protocol_sha256=sha((HERE/"PROTOCOL.md").read_bytes()),
        source_sha256=sha(Path(__file__).read_bytes()),original_blind_sha256=frozen,
        original_native_candidates_sha256=blind["immutable_candidate_sha256"],labels_opened=False))
    measured={}; proven={}

    def scan_wrapped(transfer,dan,nor,src,native,production,origin,plans,sizes):
        scan=transfer["scan"]
        doc=iter(sorted(plans))
        def measure(g,cells,geo,prod,window,rc,helpers):
            start=next(doc)
            captures=[]
            search=helpers["search_frame"]
            def paused(power,bounds):
                result=search(power,bounds)
                captures.append((bounds,result[0]))
                return result
            result=scan(g,cells,geo,prod,window,rc,helpers|{"search_frame":paused})
            found=result[0]
            bounds,ratios=captures[0]
            inferior=best_near_metrics(bounds,ratios,nor,found)
            types={(q[3],q[4]) for q in found}|set(inferior)
            metrics={(f,r):phase_metrics(rc,f,r) for f,r in sorted(types)}
            measured[start]=(len(found),inferior,metrics)
            return result
        return real_scan_way(transfer|{"scan":measure},dan,nor,src,native,production,origin,plans,sizes)

    def immutable(name,value):
        if name=="ais.json":
            return save("reference.json",value)
        path=ORIGINAL/name
        old_bytes=path.read_bytes()
        if name=="prelock.json":
            historical=json.loads(old_bytes)["geometry_metadata"][-1]
            current=value["geometry_metadata"][-1].copy()
            value["geometry_metadata"][-1]["sha256"]=historical["sha256"]
            if {k:v for k,v in current.items() if k!="sha256"}!={k:v for k,v in historical.items() if k!="sha256"}:
                raise ValueError("Only the public CMR serialized checksum can vary")
            proven["public_cmr_raw_response_old_and_new"]=[historical["sha256"],current["sha256"]]
        if name not in ("prelock.json","blind.json") or encode(value)!=old_bytes:
            raise ValueError("Original locked geometry or blind receipt differs")
        proven[name]=sha(old_bytes)
        return proven[name]

    def join(prior, transfer, archive, native, locked, epoch, admissible, alerts):
        if frozen!=proven.get("blind.json") or len(alerts)!=73:
            raise ValueError("Original 73 alert receipt did not exactly reproduce")
        survey=diagnostics(alerts,measured)
        ref_lock=save("morphology.json",dict(prelock_sha256=pre,proof=proven,
            original_native_candidate_sha256=transfer["array_digest"](alerts),echo_blocks=84,
            waveform_bytes=17870578,conditional_area_km2=147.875,**survey))
        print("Morphology committed before AIS.",survey["fixed_alert_shapes"],
              survey["paired_same_window_near_threshold_shapes"],flush=True)
        t=native["t"]+epoch
        coast=unary_union([box(x*250,y*250,(x+1)*250,(y+1)*250) for x,y in locked])
        tracks,receipt,pos=prior["local_ais"](archive,{27:(float(t[0]),float(t[-1]))},{27:coast},transfer)
        strict,moving=references["reference_fill"](tracks,pos,transfer,t,admissible,{},30,0,False)
        assoc=references["assign"]
        build=references["distances"]
        exact={r:len(assoc(build(strict,alerts),r)[0]) for r in (120,200,240)}
        motion={r:len(assoc(build(moving,alerts),r)[0]) for r in (120,200,240)}
        selected,edges,_=assoc(build(strict,alerts),240)
        if len(strict)!=3 or len(moving)!=2 or set(exact.values())!={1} or set(motion.values())!={1} or len(selected)!=1:
            raise ValueError("Strict sparse reference replay differed")
        _,j=next(iter(selected))
        _,_,s,f,r,_,_=alerts[j]
        positive=describe([measured[s][2][f,r]])
        return dict(morphology_pre_AIS_sha256=ref_lock,original_candidate_set_size=73,
                    all_qualified_reference_identities=len(strict),moving_at_least_1_kn=len(moving),
                    match_whole_scope_at_radius_m=exact,moving_matches_at_radius_m=motion,
                    reference_edges_within_240m=edges,strict_original_link_morphology=positive,
                    unresolved_identity_count=72,unknown_positives_negatives_and_false_alarm_rate=True,
                    official_AIS=receipt)

    with patch.dict(original,scan_way=scan_wrapped,write=immutable,references=join):
        old["run"](chart,archive)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ordinary_chart",type=Path)
    parser.add_argument("ordinary_official_archive",type=Path)
    flags=parser.parse_args()
    execute(flags.ordinary_chart,flags.ordinary_official_archive)
