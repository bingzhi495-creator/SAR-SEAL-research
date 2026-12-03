"""Candidate-conditional Joshi-style and reference-cell CFAR on ordinary West RD."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from scipy.special import gammaln, kve

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
TAPS=np.arange(-48,49)
REF=np.abs(TAPS)>12
CUT=np.abs(TAPS)<=8
APERTURE=128
MEDIAN=81
TAPER=np.hanning(APERTURE)[None,:,None]
ARMS=("ca","os","k_uncensored","joshi_k","joshi_k_vh")
POWER_EPS=np.finfo(float).tiny


def reference_mask(traces):
    average=np.abs(traces).mean(axis=1)
    trend=median_filter(average,size=(1,MEDIAN),mode="reflect")
    mad=median_filter(np.abs(average-trend),size=(1,MEDIAN),mode="reflect")
    sigma=np.maximum(savgol_filter(1.4826*mad,MEDIAN,2,axis=-1,mode="mirror"),0.)
    return (average<=trend+4.*sigma) & REF,trend


def ratio(num,den):
    baseline=np.maximum(den.mean(axis=1,keepdims=True)*1e-12,POWER_EPS)
    return num/np.maximum(den,baseline)


def k_negative_log_survival(peak,nu):
    p=np.maximum(np.asarray(peak,dtype=float),1e-12)
    out=p.copy()
    selected=np.isfinite(nu)&(nu<=50.)
    t=p[selected]*nu[selected]
    z=2.*np.sqrt(t)
    log_s=np.log(2.)-gammaln(nu[selected])+.5*nu[selected]*np.log(t)+np.log(kve(nu[selected],z))-z
    out[selected]=-np.minimum(log_s,0.)
    return out


def k_score(power,ref):
    count=ref.sum(axis=1)
    reference=np.einsum("bfr,br->bf",power,ref,optimize=True)/np.maximum(count,1)[:,None]
    flat=ratio(power,reference[:,:,None])
    # Each retained reference frequency has empirical mean one after whitening.
    samples=APERTURE*np.maximum(count,1)
    mean=np.einsum("bfr,br->b",flat,ref,optimize=True)/samples
    second=np.einsum("bfr,br->b",flat**2,ref,optimize=True)/samples
    contrast=.5*second/np.maximum(mean**2,POWER_EPS)-1.
    v=np.full(len(mean),np.inf)
    real=contrast>0
    v[real]=np.maximum(.1,1./contrast[real])
    peak=flat[:,:,CUT].max(axis=(1,2))/np.maximum(mean,1e-12)
    return k_negative_log_survival(peak,v)


def estimate(traces):
    cleaned,scale=reference_mask(traces)
    min_scale=np.maximum(scale.mean(axis=1,keepdims=True)*1e-12,POWER_EPS)
    detrended=traces/np.maximum(scale,min_scale)[:,None,:]
    power=np.abs(np.fft.fft(detrended*TAPER,axis=1))**2
    outside=power[:,:,REF]
    mean=outside.mean(2)
    rank=int(np.ceil(.75*outside.shape[2]))-1
    os=np.partition(outside,rank,axis=2)[:,:,rank]
    tested=power[:,:,CUT]
    ca=10.*np.log10(np.maximum(ratio(tested,mean[:,:,None]).max(axis=(1,2)),1e-12))
    ordered=10.*np.log10(np.maximum(ratio(tested,os[:,:,None]).max(axis=(1,2)),1e-12))
    normal=k_score(power,np.broadcast_to(REF,cleaned.shape))
    joshi=k_score(power,cleaned)
    return np.column_stack((ca,ordered,normal,joshi)),cleaned.sum(axis=1)


def take(raw,par,coords,native):
    center,row,col=coords.T
    ranges=col[:,None]+TAPS
    t=center.astype(int)[:,None]+np.arange(-APERTURE//2,APERTURE//2)
    loc,_,_=native.radar.phase_coordinates(par,t[:,:,None],row[:,None,None],ranges[:,None,:])
    good=np.all((loc>=0.)&(loc<511.),axis=(1,2))&(t[:,0]>=0)&(t[:,-1]<len(raw))
    geo=par[0]
    good &= np.all(geo.valid(geo.pulse(row)[:,None],ranges),axis=1)
    out=np.full((len(coords),4),np.nan)
    kept=np.zeros(len(coords),int)
    if not good.any():
        return out,kept
    tt=t[good]
    bins=loc[good]
    left=bins.astype(int)
    d=bins-left
    sample=(1.-d)*raw[tt[:,:,None],left]+d*raw[tt[:,:,None],left+1]
    midpoint=center[good]-.5
    _,f,k=native.radar.phase_coordinates(par,midpoint[:,None],row[good,None],ranges[good])
    lag=tt[:,:,None]-midpoint[:,None,None]
    phase=lag*(f[:,None,:]+.5*k[:,None,:]*lag)
    out[good],kept[good]=estimate(sample*np.exp(-2j*np.pi*phase))
    return out,kept


def measure(r,data,day,views):
    order=tuple(views)
    flat=np.vstack([views[k][:,1:] for k in order]).astype(int)
    unique,inv=np.unique(flat,axis=0,return_inverse=True)
    value=np.full((len(unique),len(ARMS)),np.nan)
    retained=np.zeros((len(unique),2),int)
    spacings=[]
    if day!=r.wind["EARLY"][0]:
        native=r.native
        files,_=native.radar.raw_paths(day)
        crops,sensors=native.choose_crops(day,unique,files)
        grouped=defaultdict(list)
        for i,(key,pt,_) in crops.items():
            grouped[key].append((i,pt))
        for key,rows in grouped.items():
            _,_,vv,vh,_=files[key]
            channels=[np.load(path,mmap_mode="r",allow_pickle=False) for path in (vv,vh)]
            spacings.extend(p[2] for p in sensors[key])
            for start in range(0,len(rows),16):
                ids,loc=map(np.asarray,zip(*rows[start:start+16]))
                observed=[take(a,b,loc,native) for a,b in zip(channels,sensors[key],strict=True)]
                patch0,keep0=observed[0]
                patch1,keep1=observed[1]
                retained[ids]=np.column_stack((keep0,keep1))
                good=(keep0>=12)&(keep1>=12)&np.isfinite(patch0).all(1)&np.isfinite(patch1).all(1)
                value[ids[good],:4]=.5*(patch0[good]+patch1[good])
                value[ids[good],4]=patch1[good,3]
    spans=np.cumsum([0]+[len(views[s]) for s in order])
    result={}
    for s,a,b in zip(order,spans[:-1],spans[1:],strict=True):
        result[s]=value[inv[a:b]]
    common=np.isfinite(value).all(1)
    q=retained[common]
    return result,{"unique_high_candidates":len(unique),"common_support":int(common.sum()),
                   "paired_spacing_m_range":[min(spacings),max(spacings)] if spacings else None,
                   "retained_reference_columns_q10_q50_q90":{
                     band:np.quantile(q[:,j],[.1,.5,.9]).tolist() if common.any() else None
                     for j,band in enumerate(("VV","VH"))}}


def prepare(r,data,day,scopes):
    original={s:r.engine.original(data,day,s) for s in scopes}
    high={s:a[a[:,0]>=r.CUT] for s,a in original.items()}
    values,receipt=measure(r,data,day,high)
    print(day,receipt["common_support"],"/",receipt["unique_high_candidates"],flush=True)
    return {s:(original[s],high[s],values[s]) for s in scopes},receipt


def attach(r,data,project,day,scope,shot,is_early):
    e=r.engine
    orig,high,values=shot
    if is_early:
        refs,grid=e.references(project,data,day)
        graph,_=e.scene(orig,e.sphere(orig,grid),refs)
    else:
        origin=e.audit.origin(data,day,e.original(data,day,"full"))
        graph=e.scene_for(orig,e.audit.references(project,data,day,origin)[scope],origin)
    return graph,high,values


def rank(r,frames,arm,gate=None):
    marked={}
    for day,(graph,high,x) in frames.items():
        ok=np.isfinite(x).all(1)
        if gate is not None:
            # The classical score only gates the fixed original candidate list.
            picked=~ok|(x[:,ARMS.index(arm)]>=gate)
            marked[day]=graph.mark(high[picked])
        else:
            score=high[ok].copy()
            if arm=="original":
                marked[day]=graph.mark(score)
            else:
                score[:,0]=x[ok,ARMS.index(arm)]
                marked[day]=graph.mark(score)
    return r.engine.rank_inputs(marked)


def full_reference(r,frames):
    return r.engine.rank_inputs({day:graph.mark(high) for day,(graph,high,_) in frames.items()})


def operating(r,calibration):
    n,area=r.engine.EXPECTED_TRAIN_AND_LOCK
    s=r.engine.earlier_score
    original=full_reference(r,calibration)
    base=s.snapshot(original,r.CUT,n,area)
    target={d:v["tp"] for d,v in base["days"].items()}
    assert target=={"20200719":22,"20200724":49}
    supported=rank(r,calibration,"original")
    support_at_floor=s.snapshot(supported,r.CUT,n,area)
    n_visible=support_at_floor["tp"]
    assert n_visible>0
    condition={}
    for arm in ("original",*ARMS):
        values=rank(r,calibration,arm)
        threshold=s.summarize(values,n_visible,area)["cal_recall80"]
        condition[arm]=s.snapshot(values,threshold,n_visible,area)
    gates={}
    for j,arm in enumerate(ARMS):
        sample=np.concatenate([x[np.isfinite(x).all(1),j] for _,_,x in calibration.values()])
        cuts=np.unique(np.quantile(sample,np.linspace(0,1,21))).tolist()
        options=[{"score_gate":None,"point":base}]
        for measure_cut in cuts:
            obs=rank(r,calibration,arm,measure_cut)
            point=s.snapshot(obs,r.CUT,n,area)
            options.append({"score_gate":measure_cut,"point":point})
        candidates=[x for x in options if all(x["point"]["days"][d].get("tp",0)>=t for d,t in target.items())]
        gates[arm]={"selected":min(candidates,key=lambda a:(a["point"]["fp"],a["score_gate"] is not None,
                                                      a["score_gate"] or 0.)),
                    "trials":options}
    return {"ordinary_threshold":r.CUT,"per_day_must_keep":target,"original_full":base,
            "july_matched_ships_on_common_support":n_visible,"july_common_raw_at_orig":support_at_floor,
            "shared_support_conditions":condition,"full_scope_filters":gates}


def prefix_metrics(marked, matched_target):
    """Use complete equal-score groups for candidate-ranking AP and a fixed hit count."""
    combined=sorted((p for date in marked.values() for p in date),key=lambda p:-p[0])
    value=np.array([p[0] for p in combined])
    role=np.array([p[1] for p in combined])
    ends=np.flatnonzero(np.r_[value[:-1]!=value[1:],True])
    tp=np.cumsum(role=="tp")[ends]
    fp=np.cumsum(np.isin(role,("explicit_nonship","unmatched","duplicate")))[ends]
    precision=np.divide(tp,tp+fp,out=np.zeros(len(tp)),where=(tp+fp)>0)
    area=float(np.sum(np.diff(np.r_[0,tp])*precision)/tp[-1]) if tp[-1] else None
    meets=np.flatnonzero(tp>=matched_target)
    fixed=float(value[ends[meets[0]]]) if len(meets) else None
    return area,fixed


def replay(r,frames,lock,n,area):
    s=r.engine.earlier_score
    base=full_reference(r,frames)
    baseline=s.snapshot(base,r.CUT,n,area)
    out={"full_original_high":baseline,"conditional_on_common":{},"full_rank_filter":{}}
    source=rank(r,frames,"original")
    old=lock["shared_support_conditions"]["original"]
    matched_target=s.snapshot(source,old["threshold"],n,area)["tp"]
    for arm in ("original",*ARMS):
        rows=rank(r,frames,arm)
        floor=min((x[0] for row in rows.values() for x in row),default=None)
        common_at_all=s.snapshot(rows,floor,n,area)
        locked=lock["shared_support_conditions"][arm]
        thresholds=s.summarize(rows,n,area)
        pool_ap,matched_gate=prefix_metrics(rows,matched_target)
        out["conditional_on_common"][arm]={
            "shared_pool_matches":common_at_all,"shared_pool_ranking_ap":pool_ap,
            "hindsight_matched_to_original_locked_hits":s.snapshot(rows,matched_gate,n,area),
            "july_threshold_snapshot":s.snapshot(rows,locked["threshold"] if locked else None,n,area),
            "hindsight":{k:s.snapshot(rows,thresholds[k],n,area) for k in ("cal_recall80","area","area_precision90")},
        }
    for arm,x in lock["full_scope_filters"].items():
        selected=x["selected"]["score_gate"]
        fixed=base if selected is None else rank(r,frames,arm,selected)
        out["full_rank_filter"][arm]=s.snapshot(fixed,r.CUT,n,area)
    return out


def run(data,project,output):
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    early={d:prepare(r,data,d,("full",)) for d in r.wind["EARLY"]}
    prepared={d:attach(r,data,project,d,"full",x[0]["full"],True) for d,x in early.items()}
    lock=operating(r,prepared)
    lock["support"]={d:x[1] for d,x in early.items()}
    lock["late_reference_read_before_lock"]=False
    file=output/"lock.json"
    r.engine.save(file,lock)
    digest=sha256(file.read_bytes()).hexdigest()
    print("July locked",digest,"supported July ships",lock["july_matched_ships_on_common_support"],flush=True)

    late={d:prepare(r,data,d,tuple(r.engine.SCOPES)) for d in r.wind["LATE"]}
    aggregate={}
    for scope,(area,n) in r.engine.SCOPES.items():
        cells={d:attach(r,data,project,d,scope,x[0][scope],False) for d,x in late.items()}
        result=replay(r,cells,lock,n,area)
        result["area_km2"]=area
        result["ship_references"]=n
        result["common_scope_participation"]={d:int(np.isfinite(x[2]).all(1).sum()) for d,x in cells.items()}
        if scope=="full":
            assert (result["full_original_high"]["tp"],result["full_original_high"]["fp"])==(136,631)
        print(scope,{k:(z["tp"],z["fp"]) for k,z in result["full_rank_filter"].items()},flush=True)
        aggregate[scope]=result
    r.engine.save(output/"results.json",{"lock_sha256":digest,"late_support":{d:x[1] for d,x in late.items()},
                     "scopes":aggregate,"new_raw_cache":False,"formal_confirmation_scored":False})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    cli.add_argument("--out",type=Path,default=HERE)
    args=cli.parse_args()
    sys.path[:0]=[str(args.project/n) for n in ("tools_local","power_rd_projection","")]
    run(args.data,args.project,args.out)
