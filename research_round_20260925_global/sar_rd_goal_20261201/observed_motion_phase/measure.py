"""Probe measured VV echo against equally anchored motion and static hypotheses."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import root

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
sys.path.insert(0,str(PARENT/"october_coherent_rd"))
from project_complex import DATA,OLD,ROOT,geo,group_info,interpolation,read,write
sys.path.insert(0,str(PARENT/"single_pass_motion_identifiability"))
from diagnose_ambiguity import distances,observables
from physical import C,EPOCH,read_historical


@lru_cache(maxsize=7)
def signal(group):
    packets,t,_,_,rc=group_info(group)
    records=read(ROOT/"october_independent_pass/product_xml.json")["sources"]
    row=next(r for r in records if r["member"]=="annotation/iw-vv.xml")
    xml=OLD/"official_xml"/row["product"]/"annotation_vv.xml"
    assert sha256(xml.read_bytes()).hexdigest()==row["sha256"]
    p=geo(packets,xml,xml.parent/"manifest.safe")
    return rc,t,p


def candidate_positions(s,vel):
    zx=np.zeros(2)
    target=np.asarray(observables(s,zx,s.en))
    updates=s.delta(s.en-vel)
    def fit(d):return (np.asarray(observables(s,d,vel))-target)*[1,100]
    sol=root(fit,updates,jac=lambda d:s.jac*np.array([1,100])[:,None])
    err=np.max(abs(fit(sol.x)))
    assert err<2.e-5
    return sol.x,err


def rates(s,t):
    velocities={"historical":s.en,"static":np.zeros(2),"opposite":-s.en,
                "rotate_left":np.array([-s.en[1],s.en[0]]),"rotate_right":np.array([s.en[1],-s.en[0]])}
    values={}
    progress=t-(s.utc-EPOCH.timestamp())
    errors=[]
    for label,v in velocities.items():
        origin,e=candidate_positions(s,v)
        values[label]=distances(s,origin,v,progress)/C
        errors.append(e)
    return values,max(errors)


def response(rc,tracks,cfg,indices):
    off=np.arange(-3.,4)[:,None]
    window=np.hanning(len(indices))
    anchor=np.mean(tracks["static"][indices])
    ef=cfg["carrier_hz"]
    cf=cfg["physical_range_origin_s"]
    fs=cfg["fs"]
    aligned={}
    for method,coordinate in tracks.items():
        desired=coordinate[indices]
        p=np.exp(2j*np.pi*ef*(desired-anchor))
        amplitude={}
        for path in ("own_range","identical_static_range"):
            distance=desired if path=="own_range" else tracks["static"][indices]
            addr=(distance-cf)*fs+off
            q,ok=interpolation(rc,indices,addr)
            if not np.all(ok):return None
            amplitude[path]=np.abs(np.sum(q*p*window,axis=1))**2/np.sum(window**2)
        aligned[method]=amplitude
    # Current method chooses a delay offset only from the static hypothesis.
    j=int(np.argmax(aligned["static"]["identical_static_range"]))
    report={}
    for label,arm in aligned.items():
        for path,v in arm.items():
            base=aligned["static"][path]
            if min(v[3],base[3],v[j],base[j])<=0:return None
            report[f"{label}/{path}"]=dict(zero_offset_contrast_db=float(10*np.log10(v[3]/base[3])),
                  common_static_selected_offset_db=float(10*np.log10(v[j]/base[j])),
                  all_fixed_offsets_median_db=float(np.median(10*np.log10(v/base))))
    return report


def quantify(rows):
    result={}
    for key in rows[0]:
        result[key]={}
        for field in ("zero_offset_contrast_db","common_static_selected_offset_db","all_fixed_offsets_median_db"):
            t=[r[key][field] for r in rows]
            result[key][field]=dict(median=float(np.median(t)),larger_than_static=sum(x>1.e-9 for x in t),
                                   quantiles=np.quantile(t,[0,.25,.75,1]).tolist())
    return result


def compare_bank(rows):
    mode="common_static_selected_offset_db"
    keys=[k for k in rows[0] if k.endswith("/identical_static_range")]
    real="historical/identical_static_range"
    return dict(historical_is_strict_top=sum(row[real][mode]>max(row[k][mode] for k in keys if k!=real)+1e-9
                  for row in rows), historical_exceeds={k.split("/")[0]:sum(row[real][mode]>row[k][mode]+1e-9 for row in rows)
                  for k in keys if k!=real})


def run():
    _,sites,_,info=read_historical()
    out=defaultdict(list);errs=[];miss=defaultdict(int)
    assert len(sites)==14
    for s_candidates in sites.values():
        # Keep the earliest usable segment exposure for the primary per-ship comparison.
        for j,s in enumerate(sorted(s_candidates,key=lambda v:v.utc)):
            rc,t,cfg=signal(s.group)
            templates,e=rates(s,t)
            errs.append(e)
            i=int(np.argmin(abs(t-(s.utc-EPOCH.timestamp()))))-31
            for time,idx in (("64",np.arange(i,i+64)),("full",np.arange(len(t)))):
                outcome=response(rc,templates,cfg,idx)
                if outcome is None:
                    miss[time]+=1;continue
                out["all_passes",time].append(outcome)
                if j==0:out["first_burst_per_ship",time].append(outcome)
    qualified={}
    for (portion,frame),v in out.items():
        qualified.setdefault(portion,{})[frame]=dict(n=len(v),within=quantify(v),template_comparison=compare_bank(v))
    write(HERE/"results.json",dict(independent_vessels=len(sites),burst_contacts=info["usable_burst_records"],tested_motion_arms=5,
          measured_range_offsets_samples=list(range(-3,4)),max_scaled_center_constraint_residual=max(errs),
          conditional_imaging_with_reference_velocity=True,missing_range_support=dict(miss),groups=qualified,
          unproven_actual_radar_object_correspondence=True))


if __name__=="__main__":
    run()
