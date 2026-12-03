"""Lock land anchors and estimate an independent amplitude timing cue."""
import argparse
from hashlib import sha256
from scipy.stats import spearmanr
import json
from pathlib import Path
import sys

import numpy as np

from profiles import features, ridge_out_of_fold, swap_shapes
from read_public import EPOCH, public_geometry, read_calibration, read_orbit

HERE=Path(__file__).resolve().parent
ROWS=(160,416,673,930,1186)
C=299792458.


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")


def load(path):
    return json.loads(path.read_bytes())


def prepare(project,out,group=10):
    sys.path.insert(0,str(project/"tools_local"))
    _,_,support=public_geometry(project,group)
    cal=read_calibration()
    _,orbit=read_orbit()
    addition={} if group==10 else {"burst":group,"transfer_plan_sha256":sha256((HERE/"TRANSFER_ZH.md").read_bytes()).hexdigest()}
    save(out,dict(**addition,support=support,calibration=cal,orbit=orbit,window_starts=ROWS,
                  shift_sweep_rc_bins=list(range(-8,9,2)),ais_or_target_labels_used=False,
                  formal_confirmation_scored=False,
                  protocol_sha256=sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()))


def three_ranges(xyz,t,orbit,delay):
    """First-order receive-time correction from independently sampled orbit."""
    tx=orbit(t-delay)
    rx=orbit(t)
    rxv=orbit(t,1)
    launch=tx[None] - xyz[:,None,:]
    first = np.linalg.norm(launch,axis=-1)
    dt=(2.*first/C-delay)
    arrive=rx[None] + dt[:,:,None]*rxv[None] - xyz[:,None,:]
    return (first+np.linalg.norm(arrive,axis=-1))/C


def power(rc,query,phase):
    floor=np.floor(query).astype(int)
    if not np.all((floor>=0)&(floor<rc.shape[1]-1)):
        raise ValueError("Range interpolation outside actual support")
    x=np.arange(rc.shape[0])
    z=rc[x,floor] + (query-floor)*(rc[x,floor+1]-rc[x,floor])
    w=np.hanning(rc.shape[0])
    window_sum=(z*phase)@w
    return np.abs(window_sum)**2/np.sum(w**2), (np.abs(z)**2) @ (w*w)/np.sum(w**2)


def echo_readouts(xyz,pulses,echo,clock,cal,orb):
    nominal=clock["rank"]*clock["pri"]+clock["swst"]
    origin=nominal+cal["offset_timer_seconds"]
    tau=[three_ranges(xyz,t,orb,nominal) for t in pulses]
    cols=[(x-origin)*clock["fs_hz"] for x in tau]
    phases=[np.exp(2j*np.pi*cal["carrier_hz"]*(x-x[:,[31]])) for x in tau]
    mask=np.logical_and.reduce([(x.min(axis=1)>=9.) & (x.max(axis=1)<echo.shape[-1]-10.) for x in cols])
    q=[x[mask] for x in cols]
    phase=[x[mask] for x in phases]
    center=np.column_stack([power(echo[2],q[2]+step,phase[2])[0] for step in range(-8,9,2)])
    choice=2*center.argmax(axis=1)-8
    output=[power(e,r+choice[:,None],z) for e,r,z in zip(echo,q,phase,strict=True)]
    coherent, raw=np.asarray(output).transpose(1,2,0)
    return coherent,raw,mask,choice,tau[2][mask,31]*C/2


def statistics(error):
    a=np.abs(error)
    return dict(n=len(a),median_m=float(np.median(a)),mean_m=float(a.mean()),
                p90_m=float(np.percentile(a,90)),within_120_m=int((a<=120.).sum()),
                within_240_m=int((a<=240.).sum()))


def read_signal(inputfile,group):
    with np.load(inputfile,allow_pickle=False) as currents:
        rc=currents["rc"]
        utc=currents["pulse_utc_s"]
        t=(currents["pulse_utc_origin_s"]-EPOCH.timestamp())[:,None]+currents["pulse_utc_offset_s"]
        clock={p:float(currents[p]) for p in ("fs_hz","rank","pri","swst")}
        assert tuple(currents["window_start_rows"])==ROWS and int(currents["raw_group"])==group
    assert rc.ndim==3 and rc.shape[:2]==utc.shape==(5,64)
    assert np.all(np.diff(t,axis=1)>0) and np.all(np.diff(t[:,0])>0)
    assert np.all(np.isfinite(rc)) and np.max(np.abs(np.diff(t,axis=1)-clock["pri"]))<1./65536
    return rc,utc,t,clock


def compute(project,lock,inputfile,output):
    sys.path.insert(0,str(project/"tools_local"))
    baseline=load(lock)
    xyz,fold,support=public_geometry(project)
    assert baseline["support"]==support
    assert baseline["protocol_sha256"]==sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest()
    ca=read_calibration()
    orb,orbmeta=read_orbit()
    assert ca==baseline["calibration"] and orbmeta==baseline["orbit"]
    rc,utc,t,clock=read_signal(inputfile,10)
    coh,inc,mask,offset,slant=echo_readouts(xyz,t,rc,clock,ca,orb)
    valid=np.isfinite(coh).all(axis=1)&(coh>0).all(axis=1)&np.isfinite(inc).all(axis=1)&(inc>0).all(axis=1)
    fold=fold[mask][valid]
    total=len(fold)
    c=coh[valid]
    im=inc[valid]
    dist=slant[valid]
    mid=t[2].mean()
    satellite=orb(mid)
    tangent=orb(mid,1)
    radial=satellite/np.linalg.norm(satellite)
    along=tangent-np.dot(tangent,radial)*radial
    along/=np.linalg.norm(along)
    y=(xyz[mask][valid]-xyz.mean(axis=0))@along
    other=[0,1,3,4]
    tc=(t.mean(axis=1)-mid)[other]
    physical=features(c[:,other],dist,tc)
    incoh=features(im[:,other],dist,tc)
    same=physical[:,:3]
    ref=np.column_stack((same, same[:,2]**2,same[:,0]*same[:,2]))
    exchanged=np.column_stack((same,swap_shapes(physical[:,-2:],dist,fold)))
    common=dict(supports=support,measured_land_points=total,
                measured_counts_by_fold=np.bincount(fold,minlength=4).tolist(),
                offsets_by_RC_bin={int(s):int(np.count_nonzero(offset[valid]==s)) for s in np.unique(offset[valid])},
                window_centers_s_after_reference=[float(r) for r in t.mean(axis=1)], 
                nominal_center_clock="2024-10-26T05:08:38 UTC",
                time_along_ground_min_max_m=[float(np.min(y)),float(np.max(y))])
    enough = total>=32 and np.min(np.bincount(fold,minlength=4))>=4
    if not enough:
        pairs=np.triu((fold[:,None]==fold)&(abs(dist[:,None]-dist)<=3000.)&(abs(y[:,None]-y)>=240.),1)
        a,b=np.nonzero(pairs)
        score={}
        for name,x in {"coherent":physical,"unphased":incoh,"scrambled":exchanged}.items():
            score[name]=dict()
            for label,image in zip(("later_amplitude_ratio","later_power_centroid"),x[:,-2:].T,strict=True):
                product=(image[a]-image[b])*(y[a]-y[b])
                score[name][label]={str(int(f)):dict(pairs=int((fold[a]==f).sum()),
                    agreed=int(((product>0)&(fold[a]==f)).sum()),
                    opposite=int(((product<0)&(fold[a]==f)).sum()),
                    tied=int(((product==0)&(fold[a]==f)).sum())) for f in np.unique(fold[a])}
        save(output,dict(status="descriptive_land_only",**common,ordering=score,
                         cross_fitted_position_model_evaluated=False,ais_or_target_labels_used=False,
                         ground_vessel_positions_corrected=0,formal_confirmation_scored=False))
        return
    sets={"time_shape":physical,"main_effects":ref,"shuffled_time_shape":exchanged,
          "incoherent_time_shape":incoh}
    strongest=c[:,2]>=np.quantile(c[:,2],.75)
    out={}
    for name,design in sets.items():
        estimate=ridge_out_of_fold(design,y,fold)
        err=estimate-y
        out[name]=dict(total=statistics(err),strongest_center_quartile=statistics(err[strongest]),
                       folds={int(f):statistics(err[fold==f]) for f in np.unique(fold)},
                       spearman=float(spearmanr(estimate,y).statistic))
    save(output,dict(status="measured",supports=support, measured_land_points=total,
                     measured_counts_by_fold=np.bincount(fold,minlength=4).tolist(),
                     strength_support_offsets_rc_bins={int(s):int(np.count_nonzero(offset[valid]==s)) for s in np.unique(offset[valid])},
                     true_window_centers_utc=[float(r) for r in utc.mean(axis=1)],
                     window_offsets_seconds_from_center=tc.tolist(),
                     land_along_projection_span_m=float(np.ptp(y)),readouts=out,
                     ais_or_target_labels_used=False,ground_vessel_positions_corrected=0,
                     formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","compute"))
    p.add_argument("--project",type=Path,required=True)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path,default=HERE/"results.json")
    a=p.parse_args()
    lock=HERE/"lock.json"
    if a.stage=="prepare":
        prepare(a.project,lock)
    else:
        compute(a.project,lock,a.input,a.output)

