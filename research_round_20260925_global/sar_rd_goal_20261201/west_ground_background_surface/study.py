"""Test physical RD background extrapolation at the original vessel candidates."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ARMS = ("flat_background", "true_surface", "opposite_surface")
WIDTHS = (0., .25, .5, 1., 2., 3.)
NAMES = ("lock.json", "results.json")


def basis():
    y,x=np.mgrid[-16:17,-16:17]
    return np.column_stack((np.ones(y.size),y.ravel()/16.,x.ravel()/16.))


GRID=basis()
XY=np.rint(GRID[:,1:]*16).astype(int)
R2=(XY**2).sum(axis=1)
CLOSE=np.max(abs(XY),axis=1)<=1
NEAR=(R2>4**2)&(R2<=8**2)
FAR=(R2>8**2)&(R2<=16**2)


def fit_layer(v,visible):
    """Estimate two projected log-power planes from the observed far-ring pixels."""
    x=GRID[FAR]
    a=v[:,:,FAR]
    in_mask=visible[:,None,FAR]
    weights=np.broadcast_to(in_mask,a.shape).astype(float)
    for step in range(3):
        lhs=np.einsum("ncg,gi,gj->ncij",weights,x,x)
        # Identical small stabilizer for all branches; cut-out patches have already passed admission.
        lhs += 1e-7*np.eye(3)
        rhs=np.einsum("ncg,gi,ncg->nci",weights,x,a)
        beta=np.linalg.solve(lhs,rhs[...,None])[...,0]
        if step<2:
            resid=abs(a-np.einsum("gi,nci->ncg",x,beta))
            scale=np.maximum(np.nanmedian(np.where(in_mask,resid,np.nan),axis=2)*1.4826,.05)
            weights=in_mask*np.minimum(1.,1.345*scale[...,None]/resid.clip(min=1e-10))
    return beta


def summarize(power,visible):
    occupancy=visible[:,NEAR].mean(axis=1)
    output=np.zeros((len(power),8))
    output[:,0]=occupancy
    geometry=np.einsum("ng,gi,gj->nij",visible[:,FAR],GRID[FAR],GRID[FAR])
    valid=(visible[:,FAR].sum(1)>=30)&(visible[:,NEAR].sum(1)>=30)&(visible[:,CLOSE].sum(1)>=5)
    valid &= np.linalg.eigvalsh(geometry)[:,0]>=.5
    errors=np.full((len(power),2),np.nan)
    if not valid.any():
        return output,dict(valid=valid,error_true=errors[:,0],error_wrong=errors[:,1])
    v=np.where(visible[valid,None],power[valid],0.)
    okay=visible[valid,None]
    beta=fit_layer(v,visible[valid])
    opposite=beta*np.array([1.,-1.,-1.])
    constant=np.nanmedian(np.where(okay[:,:,FAR],v[:,:,FAR],np.nan),axis=2)
    scale=np.maximum(np.nanmedian(np.where(okay[:,:,FAR],abs(v[:,:,FAR]-constant[...,None]),np.nan),
                                  axis=2)*1.4826,.05)
    near=v[:,:,NEAR]
    med_err=np.nanmean(np.where(okay[:,:,NEAR],abs(near-constant[...,None]),np.nan),axis=2)
    strength=[]
    center=v[:,:,CLOSE]
    original_peak=np.nanquantile(np.where(okay[:,:,CLOSE],center-constant[...,None],np.nan),.75,axis=2)
    values=[original_peak/scale]
    for j,model in enumerate((beta,opposite)):
        predicted=np.einsum("gi,nci->ncg",GRID,model)
        error=np.nanmean(np.where(okay[:,:,NEAR],abs(near-predicted[:,:,NEAR]),np.nan),axis=2)
        errors[valid,j]=error.mean(axis=1)
        strength.append(abs(med_err-error)/scale)
        measured=np.nanquantile(np.where(okay[:,:,CLOSE],center-predicted[:,:,CLOSE],np.nan),.75,axis=2)
        values.append((measured-original_peak)/scale)
    output[valid,1:]=np.column_stack((values[0],np.maximum(*strength).mean(axis=1),*values[1:]))
    return output,dict(valid=valid,error_true=errors[:,0],error_wrong=errors[:,1])


def extract(r,data,day,calls,scope):
    points=calls[:,1:].astype(int)
    np.testing.assert_array_equal(points,calls[:,1:])
    base=data/"dense_polar_channels"/day
    observed=np.full((len(calls),8),np.nan)
    outcome=np.full((len(calls),2),np.nan)
    groups=defaultdict(list)
    for i,point in enumerate(points):
        groups[tuple((point//512)*512)].append(i)
    for (top,left),rows in groups.items():
        src=r.engine.audit.ordinary(base/f"{top}_{left}.npz")
        with np.load(src,allow_pickle=False) as z:
            domain=z["domain"]
            banks=np.stack((z["vh"],z["vv"]))
            orig=z["offset"]
            sr,sc,h,w=z["core"]
        np.testing.assert_array_equal(np.asarray(orig)+[sr,sc],[top,left])
        for start in range(0,len(rows),64):
            ids=np.array(rows[start:start+64])
            sources=points[ids,None,:] + XY
            tile=sources-orig
            rr,cc=np.minimum(np.maximum(tile,0),np.array(domain.shape)-1).transpose(2,0,1)
            valid_coords=(tile[:,:,0]==rr)&(tile[:,:,1]==cc)
            inside=((sources >= (top,left)) & (sources < (top+h,left+w))).all(axis=2)
            if scope in ("train","cal"):
                # Respect the same guarded 512 grid used to select registered candidates.
                relative=sources-(top,left)
                inside &= ((relative>=32)&(relative<480)).all(axis=2)
            mask=valid_coords&inside&domain[rr,cc]
            center= (XY==0).all(axis=1)
            if not mask[:,center].all():
                raise ValueError(f"Observed center not found on {day}/{scope}")
            values,power_errors=summarize(banks[:,rr,cc].transpose(1,0,2),mask)
            good=power_errors["valid"]
            observed[ids[good]]=values[good]
            outcome[ids[good]]=np.column_stack((power_errors["error_true"][good],power_errors["error_wrong"][good]))
    return observed,outcome


def designs(calls,x,cutoff,loc,spread):
    axes=np.tanh((x-loc)/spread)
    core=np.column_stack((np.tanh((calls[:,0]-cutoff)/2.),axes[:,:4]))
    tail=(np.zeros((len(x),2)), axes[:,4:6], axes[:,6:8])
    return {n:np.column_stack((core,v)).astype(np.float32) for n,v in zip(ARMS,tail,strict=True)}


def train(r, learner, project,data,cutoff):
    frames=[]
    receipt={}
    for day in r.wind["EARLY"]:
        b=r.engine.open_bank(data,project,day,"train")
        assert not set(map(tuple,b.calls[:,1:])) & set(map(tuple,r.engine.original(data,day,"full")[:,1:]))
        ids,roles,_=r.engine.labelled(data,project,day,b.calls)
        active=roles>0
        y=roles[active]==2
        calls=b.calls[ids[active]]
        x,_=extract(r,data,day,calls,"train")
        keep=np.isfinite(x).all(axis=1)
        frames.append((calls[keep],x[keep],y[keep]))
        receipt[day]=dict(ships=int(y[keep].sum()),explicit_nonship=int((~y[keep]).sum()))
    calls,x,y=(np.concatenate(seq) for seq in zip(*frames,strict=True))
    q1,loc,q3=np.quantile(x,[.25,.5,.75],axis=0)
    scale=(q3-q1).clip(min=.125)
    # Set a common robust location and scale for both slope versions.
    ll,cc,hh=np.quantile(np.vstack((x[:,4:6],x[:,6:8])),[.25,.5,.75],axis=0)
    loc[4:8]=np.tile(cc,2)
    scale[4:8]=np.tile((hh-ll).clip(min=.125),2)
    m,fit=learner.fit(designs(calls,x,cutoff,loc,scale),calls[:,0]-cutoff,y)
    return m,loc,scale,fit|dict(train_by_date=receipt,location=loc.tolist(),scale=scale.tolist())


def grouped(r,cfar,learner,models,loc,scale,project,data,days,cutoff):
    frames,details={},{}
    for day in days:
        early=day in r.wind["EARLY"]
        calls=r.engine.original(data,day,"full")
        x, errors=extract(r,data,day,calls,"cal" if early else "full")
        good=np.isfinite(x).all(axis=1)
        delta={}
        for name, matrix in designs(calls[good],x[good],cutoff,loc,scale).items():
            vec=np.zeros(len(calls))
            vec[good]=learner.predicted(models[name],matrix,np.ones(len(matrix),bool))[0]
            delta[name]=vec
        graph,_,_=cfar.attach(r,data,project,day,"full",(calls,calls,None),early)
        frames[day]=graph,calls,delta
        diff=errors[good,1]-errors[good,0]
        details[day]=dict(candidates=len(calls),readable=int(good.sum()),
                          high_readable=int((good&(calls[:,0]>=cutoff)).sum()),
                          actual_held_error_true_median=float(np.median(errors[good,0])),
                          actual_held_error_reverse_median=float(np.median(errors[good,1])),
                          median_paired_advantage=float(np.median(diff)),actual_better=int((diff>0).sum()))
        print(day,details[day],flush=True)
    return frames,details


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(project,data,output):
    os.environ["SAR_RD_RESEARCH_ROOT"]=str(project)
    sys.path[:0]=[str(project/name) for name in ("tools_local","power_rd_projection","local_rd_input","")]
    core=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_original_halfwindow_rerank/study.py")))
    learner=core.load_script("west_rd_signed_union/study.py","surface_head")
    learner.configure_cpu()
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    anchors=json.loads((PUBLIC/"west_original_halfwindow_rerank/lock.json").read_bytes())["anchors"]
    high=anchors["high"]
    m,loc,scale,receipt=train(r,learner,project,data,high)
    arguments=(r,cfar,learner,m,loc,scale,project,data)
    early,admitted=grouped(*arguments,r.wind["EARLY"],high)
    n,area=r.engine.EXPECTED_TRAIN_AND_LOCK
    api=r.engine.earlier_score
    with patch.dict(core.select.__globals__,{"ARMS":ARMS,"WIDTHS":WIDTHS}):
        original,choices=core.select(api,r,early,n,area,anchors)
    lock=output/"lock.json"
    r.engine.save(lock,dict(protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                            early_support=admitted,training=receipt,early_reference=n,area_km2=area,
                            original=original,choices=choices,late_read_before_lock=False,
                            formal_confirmation_scored=False))
    print("Early choices locked",digest(lock),flush=True)
    late,admitted=grouped(*arguments,r.wind["LATE"],high)
    area,n=r.engine.SCOPES["full"]
    results=core.late_report(r,api,cfar,late,n,area,anchors,choices)
    diagnostics={}
    for name in ARMS:
        rows=core.ranked(r,late,name,3.)
        _,target=cfar.prefix_metrics(rows,132)
        diagnostics[name]=dict(at_original_high=api.snapshot(rows,high,n,area),
                               same_recall=api.snapshot(rows,target,n,area))
    r.engine.save(output/"results.json",dict(replay=results,wide_width_three=diagnostics,late_support=admitted,
                                             late_references=n,late_area_km2=area,lock_sha256=digest(lock),
                                             formal_confirmation_scored=False,weights_written=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if not all((HERE/name).exists()==args.verify for name in NAMES):
        raise FileExistsError("Use --verify only for an intact run")
    with TemporaryDirectory(prefix="west_background_surface_",dir=args.data) as f:
        folder=Path(f)
        run(args.project,args.data,folder)
        if args.verify:
            for name in NAMES:
                assert (folder/name).read_bytes()==(HERE/name).read_bytes(),name
            (HERE/"verification.json").write_text(json.dumps(
                dict(byte_exact_sha256={name:digest(HERE/name) for name in NAMES},
                     formal_confirmation_scored=False),indent=2)+"\n",encoding="utf8")
        else:
            for name in NAMES:
                (folder/name).replace(HERE/name)


if __name__=="__main__":
    main()
