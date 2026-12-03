"""Read actual spring coherence curves and replay incremental fixed RD vetoes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import requests
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path[:0]=[str(HERE),str(PUBLIC/"west_repeat_pass_coherence"),str(PUBLIC/"west_wind_conditioned_tail")]
import probe
from sampling import CORE_METRICS, OFFSET_M, grid_from_tile, pixel_indexes, sample_points
import evaluate as wind

engine=wind.engine
CUT=probe.ORIGINAL_HIGH
WIDTHS=(0.,.125,.25,.5,1.)
MODELS=("level_only","curve","curve_east")
HARD=("long_time_gate","long_time_gate_east","single_level_045")
AMP_CAP_TILES=20


def rows_for(data,project,day,scope):
    source=engine.audit.ordinary(data/"rd_local_scale_rank"/f"{day}_features.npz")
    with np.load(source,allow_pickle=False) as z:
        calls,features,valid=(z[f"{scope}_{n}"] for n in ("calls","features","valid"))
    reference,zone,origin=probe.read_calls(data,project,day,"full" if scope=="train" else scope)
    if scope!="train":
        np.testing.assert_array_equal(calls,reference)
        select=np.flatnonzero(calls[:,0]>=CUT)
        roles=None
    else:
        target,role,_=engine.labelled(data,project,day,calls)
        measured=valid[target] & (role>0)
        select,roles=target[measured],role[measured]
    return dict(calls=calls,local=features[select][:,[2,4]],valid=valid[select],offsets=select,zone=zone,
                xy=probe.center_xy(calls[select],origin),origin=origin,labels=roles)


def read_amp(tile):
    url=f"{probe.URL}/{tile}/{tile}_spring_vv_AMP.tif"
    bounded=4<<20
    total=0
    for attempt in range(2):
        with requests.Session() as session:
            session.trust_env=False
            with session.get(url,headers={"Accept-Encoding":"identity"},stream=True,timeout=(8,20)) as response:
                if response.status_code==404:
                    return None,{"status":404,"bytes":total,"source":url}
                response.raise_for_status()
                size=int(response.headers["Content-Length"])
                if not 0<size<=bounded:
                    raise ValueError(f"Unexpected public AMP size: {url}")
                raw=response.raw.read(size)
        total+=len(raw)
        if len(raw)==size:
            break
    if len(raw)!=size:
        raise ValueError(f"Public AMP file remained short on retry: {url}")
    with Image.open(BytesIO(raw)) as image:
        matrix=np.array(image)
        scale=image.tag_v2.get(33550)
        tie=image.tag_v2.get(33922)
        bits=image.tag_v2.get(258)
    north,west=grid_from_tile(tile)
    if (matrix.shape!=(1200,1200) or bits!=(16,) or not np.issubdtype(matrix.dtype,np.integer)
        or matrix.min()<0 or matrix.max()>65535 or not np.allclose(scale[:2],[1/1200]*2)
        or tie[:5]!=(0.,0.,0.,west,north)):
        raise ValueError(f"Invalid native AMP format: {url}")
    return matrix.astype(np.uint16,copy=False),{"status":200,"bytes":total,"size":size,"source":url}


def amplitudes(groups):
    indexes={}; tiles=set()
    for k,(xy,zone) in groups.items():
        geo=probe.inverse_utm(xy,zone)
        names,rows,columns=pixel_indexes(geo)
        indexes[k]=(names,rows,columns)
        tiles.update(names)
    if len(tiles)>AMP_CAP_TILES:
        raise ValueError("Spring amplitude raster plan exceeds the public tile cap")
    ordered=sorted(tiles)
    with ThreadPoolExecutor(max_workers=6) as threads:
        registry=dict(zip(ordered,threads.map(read_amp,ordered),strict=True))
    result={}
    for name,(labels,ys,xs) in indexes.items():
        amp=np.full(len(labels),np.nan)
        for j,(tile,r,c) in enumerate(zip(labels,ys,xs,strict=True)):
            raster=registry[tile][0]
            if raster is not None and (d:=int(raster[r,c]))>0:
                amp[j]=20*np.log10(d)-83
        result[name]=amp
    return result,{tile:r[1] for tile,r in registry.items()}


def designs(record,observed,amp):
    actual,east=observed[:,0],observed[:,1]
    response=record["calls"][record["offsets"],0]
    base=np.column_stack([response,record["local"],actual[:,0],amp])
    eligible=(record["valid"] & np.isfinite(base).all(1) & np.isfinite(actual).all(1)
              & np.isfinite(east).all(1))
    if not np.issubdtype(actual.dtype,np.floating):
        raise ValueError("Expected physical coherence proportions")
    extra=lambda a: np.column_stack((a[:,1]-a[:,0],a[:,2:].mean(1)-a[:,0]))
    design={name:np.column_stack((base,value)) for name,value in
            (("level_only",np.zeros((len(base),2))),("curve",extra(actual)),("curve_east",extra(east)))}
    veto={}
    for name,s in (("long_time_gate",actual),("long_time_gate_east",east)):
        mid=np.median(s[:,1:],axis=1)
        veto[name]=eligible & (mid>=.45) & (mid>=.90*s[:,0])
    veto["single_level_045"]=eligible & (actual[:,0]>=.45)
    return eligible,design,veto


def fit(bank):
    labels=np.concatenate([x["labels"][x["ready"]] for x in bank.values()])
    total=np.bincount(labels,minlength=3)[1:]
    if not min(total):
        raise ValueError("The historic spring collection lacks both known training classes")
    target=labels==2
    weights=len(labels)/(2.*total[labels-1])
    models={}; stamps={}
    for name in MODELS:
        x=np.concatenate([x["design"][name][x["ready"]] for x in bank.values()])
        mean=x.mean(0)
        scale=x.std(0).clip(min=.03)
        regression=LogisticRegression(C=.20,solver="lbfgs",tol=1.e-9,max_iter=300)
        regression.fit((x-mean)/scale,target,sample_weight=weights)
        if regression.n_iter_[0]>=regression.max_iter:
            raise RuntimeError("Small head did not converge at its registered budget")
        models[name]=(mean,scale,regression)
        coeff=np.r_[regression.intercept_,regression.coef_.ravel()]
        stamps[name]={"coefficients":len(coeff),"iterations":int(regression.n_iter_[0]),
                      "coefficient_sha256":sha256(coeff.astype("<f8").tobytes()).hexdigest()}
    counts={d:{"nonship":int((r["ready"]&(r["labels"]==1)).sum()),
               "ship":int((r["ready"]&(r["labels"]==2)).sum())} for d,r in bank.items()}
    return models,{"outputs":stamps,"counts":counts,"initialization":"zero","ridge_C":.20}


def baseline(record,field,observed,weather_width):
    calls,graph,listed,penalty,*_=field
    np.testing.assert_array_equal(record["calls"],calls)
    # Exact legacy COH12 center veto asks for all five positions before filtering.
    suppress=(observed[:,:,0]>0).all(1) & np.isfinite(observed[:,:,0]).all(1) & (observed[:,0,0]>=.60)
    score=calls.copy()
    score[:,0]-=weather_width*penalty["real_weather"]
    keep=(~listed) & (score[:,0]>=CUT)
    keep[record["offsets"][suppress]]=False
    return score,graph,keep


def penalties(record,models):
    good=record["ready"]
    outcomes={}
    for name,(mean,std,regression) in models.items():
        x=record["design"][name][good]
        p=np.zeros(len(good))
        if len(x):
            p[good]=regression.predict_proba((x-mean)/std)[:,0]
        outcomes[name]=p
    return outcomes


def review(frames,kind,width,n,area):
    daily={}
    for day,(record,score,graph,keep,penalty) in frames.items():
        new=score.copy()
        accept=keep.copy()
        if kind in MODELS:
            new[record["offsets"],0]-=width*penalty[kind]
        if kind in HARD:
            accept[record["offsets"][record["veto"][kind]]]=False
        daily[day]=graph.mark(new[accept & (new[:,0]>=CUT)])
    ranks=engine.rank_inputs(daily)
    return engine.earlier_score.snapshot(ranks,CUT,n,area),daily


def attach(record,curve,amp):
    ready,shape,veto=designs(record,curve,amp)
    record.update(ready=ready,design=shape,veto=veto,curve=curve,amp=amp)


def stage(data,project,days,groups,bank,models,wind_rows,wind_models,wind_width):
    working={}
    for day in days:
        k=(day,groups)
        rec=bank[k]
        field=wind.score_frame(project,data,day,groups,wind_rows[day],wind_models)
        score,graph,mask=baseline(rec,field,rec["curve"],wind_width)
        working[day]=rec,score,graph,mask,penalties(rec,models)
    return working


def calibrate(early,training,receipt,out):
    n,area=engine.EXPECTED_TRAIN_AND_LOCK
    initial,_=review(early,"baseline",0.,n,area)
    assert (initial["tp"],initial["fp"])==(71,228), initial
    width={}
    checks={}
    for name in MODELS:
        points=[{"width":w,"result":review(early,name,w,n,area)[0]} for w in WIDTHS]
        valid=[p for p in points if p["result"]["tp"]>=(4*n+4)//5]
        width[name]=min(valid,key=lambda p:(p["result"]["fp"],p["width"]))["width"]
        checks[name]=points
    hard={arm:review(early,arm,0.,n,area)[0] for arm in HARD}
    payload=dict(classifier=training,selected=width,width_trials=checks,hard_gates=hard,
                 baseline=initial,ordinary_points_only=True,late_objects_not_read_during_calibration=True,
                 formal_confirmation_scored=False,measurement=receipt)
    engine.save(out,payload)
    return payload


def unique_pairs(raw,roles,ids,z,amp,shore):
    ships=np.where(ids & (roles=="tp"))[0]
    others=np.where(ids & (roles=="explicit_nonship"))[0]
    if not min(len(ships),len(others)):
        return [],[]
    gap=np.abs(raw[ships,None]-raw[None,others])
    amp_gap=np.abs(amp[ships,None]-amp[None,others])
    coh_gap=np.abs(z[ships,None]-z[None,others])
    legal=(gap<=.20)&(amp_gap<=1.5)&(coh_gap<=.04)&(shore[ships,None]==shore[None,others])
    cost=np.where(legal,gap/.20+amp_gap/1.5+coh_gap/.04,1.e6)
    s,t=linear_sum_assignment(cost)
    valid=legal[s,t]
    return ships[s[valid]],others[t[valid]]


def matched_raw(data,project,scopes,graphs):
    for scope,working in scopes.items():
        for day,(record,_,graph,_,_) in working.items():
            if scope!="full":
                continue
            active=record["calls"][record["offsets"]]
            joint={(day,scope):(record["calls"],record["origin"],active,record["curve"][:,:,0])}
            band=probe.shore_bands(project,joint)[day,scope]
            origin=record["origin"]
            ref=engine.audit.references(project,data,day,origin)[scope]
            indices={i:j for j,i in enumerate(record["offsets"])}
            roles=np.full(len(active),"",dtype="<U20")
            for _,role,_,i in graph.mark(active):
                roles[indices[i]]=role
            observed=record["ready"] & probe.unique_nonships(graph,ref,indices,roles)
            s,n=unique_pairs(active[:,0],roles,observed,record["curve"][:,0,0],record["amp"],band)
            outcome={"pairs":len(s)}
            for k in ("curve","curve_east"):
                x=record["design"][k][:,-2:]
                d=x[n]-x[s] if len(s) else np.empty((0,2))
                outcome[k]={"nonship_larger_by_feature":np.sum(d>1.e-6,axis=0).tolist(),
                            "ties_by_feature":np.sum(np.abs(d)<=1.e-6,axis=0).tolist()}
            yield day,outcome


def evaluate(data,project,scopes,locked,lock,out):
    summary={}
    for scope,working in scopes.items():
        area,n=engine.SCOPES[scope]
        before,_=review(working,"baseline",0.,n,area)
        if scope=="full":
            assert (before["tp"],before["fp"])==(135,365), before
        else:
            assert (before["tp"],before["fp"])==(27,52), before
        support={}
        for d,(rec,_,_,keep,_) in working.items():
            remaining=keep[rec["offsets"]]
            support[d]=dict(original_high=len(remaining),original_high_common=int(rec["ready"].sum()),
                            still_kept=int(remaining.sum()),still_kept_common=int((remaining&rec["ready"]).sum()))
        summary[scope]=dict(baseline=before,coverage=support,roles_available=n,extra_budget=int(area//1000),
                            locked_head={m:review(working,m,locked["selected"][m],n,area)[0] for m in MODELS},
                            same_width_half={m:review(working,m,.5,n,area)[0] for m in MODELS},
                            fixed_gate={m:review(working,m,0.,n,area)[0] for m in HARD})
    engine.save(out,dict(scopes=summary,matched_identity=dict(matched_raw(data,project,scopes,locked)),
                          lock_sha256=sha256(lock.read_bytes()).hexdigest(),formal_confirmation_scored=False))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    cli.add_argument("--lock-file",type=Path,default=HERE/"lock.json")
    cli.add_argument("--output",type=Path,default=HERE/"results.json")
    a=cli.parse_args()
    data,project=a.data,a.project
    combinations=[(d,s) for d in wind.EARLY for s in ("train","full")]
    combinations.extend((d,s) for d in wind.LATE for s in engine.SCOPES)
    bank={k:rows_for(data,project,*k) for k in combinations}
    geos={k:(v["xy"],v["zone"]) for k,v in bank.items()}
    with ThreadPoolExecutor(max_workers=2) as workers:
        physical=workers.submit(sample_points,geos,offsets=OFFSET_M,metrics=CORE_METRICS,budget_bytes=72<<20)
        optical=workers.submit(amplitudes,geos)
        curves,coh_receipt=physical.result()
        amp,amp_receipt=optical.result()
    print("Public curve and amplitude sampled",flush=True)
    for k,v in bank.items():
        attach(v,curves[k],amp[k])
    models,training=fit({d:bank[d,"train"] for d in wind.EARLY})
    wind_rows,_=wind.archive_weather(project/"engineering_local/train_labels.tar.zst")
    wind_models,wind_training=wind.fit(project,data,wind_rows)
    wind_lock=wind.engine.audit.read(wind.HERE/"lock.json")
    assert wind_training==wind_lock["training"]
    wind_width=wind_lock["calibrated"]["catalogue_real_weather"]["selected"]["width"]
    early=stage(data,project,wind.EARLY,"full",bank,models,wind_rows,wind_models,wind_width)
    coh_receipt["coverage"]={f"{d}_{scope}":stats for (d,scope),stats in coh_receipt["coverage"].items()}
    locked=calibrate(early,training,{"coherence":coh_receipt,"amplitude":amp_receipt},a.lock_file)
    print("July working points written before late scores",flush=True)
    scopes={s:stage(data,project,wind.LATE,s,bank,models,wind_rows,wind_models,wind_width) for s in engine.SCOPES}
    evaluate(data,project,scopes,locked,a.lock_file,a.output)


if __name__=="__main__":
    main()
