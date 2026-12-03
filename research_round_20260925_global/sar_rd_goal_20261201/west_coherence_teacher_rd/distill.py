"""Use historical COH12 as training-time supervision for candidate-native VH scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import requests
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
SHORT=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_guard_aperture_adaptation/adaptive.py")))
DATES=SHORT.DATES
WIDTHS=(0.,.25,.5,1.)
ARMS=("original","hard","aligned_teacher","shuffled_teacher")


def donors(y,score):
    perm=np.arange(len(y))
    for kind in (0,1):
        rows=np.flatnonzero(y==kind)
        sorted_rows=rows[np.argsort(score[rows],kind="stable")]
        for group in np.array_split(sorted_rows,4 if len(sorted_rows)>=8 else 1):
            perm[group]=np.roll(group,1)
    return perm


def student_features(original, z):
    s=z[:,2,:]
    return np.column_stack((original[:,0],s[:,0],s[:,1]-s[:,0],s[:,2],s[:,3],s[:,2]-s[:,3]))


def fitted_model(x, hard, soft, regularization=.04):
    y=2*hard - 1
    weights=np.where(y==1, .5/(y==1).sum(),.5/(y==-1).sum())
    z=np.column_stack((np.ones(len(x)),x))

    def fun(beta):
        g=z@beta
        loss=np.sum(weights*(np.logaddexp(0.,g)-soft*g))
        penalty=.5*regularization*(beta[1:]@beta[1:])
        gradient=z.T@(weights*(expit(g)-soft))
        gradient[1:]+=regularization*beta[1:]
        return loss+penalty,gradient

    run=minimize(fun,np.zeros(z.shape[1]),method="L-BFGS-B",jac=True,options={"gtol":1e-9,"maxiter":180})
    if not run.success:
        raise ValueError(run.message)
    return run.x,int(run.nit)


@contextmanager
def public_get(url, **kwargs):
    with requests.Session() as session:
        session.trust_env=False
        with session.get(url, **kwargs) as response:
            yield response

def sample_teacher(data,project,r,calls,cache):
    audit=runpy.run_path(str(PUBLIC/"west_repeat_pass_coherence/probe.py"))
    @contextmanager
    def asset(url, **kwargs):
        if cache is None:
            with public_get(url, **kwargs) as handle:
                yield handle
        else:
            blob = (cache / url.rsplit("/", 1)[1]).read_bytes()
            yield SimpleNamespace(status_code=200, headers={"Content-Length": len(blob)},
                                  raise_for_status=lambda: None, raw=BytesIO(blob))

    audit["read_tile"].__globals__["requests"]=SimpleNamespace(get=asset)
    pos,lon,lat,_,_=SHORT.geometry_on_ground(r,project,data,"20200724",calls[:,1:])
    assert len(pos)==len(calls)
    keys=audit["tile_labels"](np.column_stack((lat,lon)))
    tiles=sorted(set(keys))
    if len(tiles)>8:
        raise ValueError("above the published input tile budget")
    with ThreadPoolExecutor(max_workers=4) as pool:
        found=dict(zip(tiles,pool.map(audit["read_tile"],tiles),strict=True))
    values=np.zeros(len(calls))
    for i,(where,a,b) in enumerate(zip(keys,lat,lon,strict=True)):
        matrix=found[where][0]
        if matrix is not None:
            ri=int((np.floor(a)+1-a)*1200)
            ci=int((b-np.floor(b))*1200)
            values[i]=matrix[ri,ci]/100.
    return values, {t:v[1] for t,v in found.items()}


def fit(r,project,data,cache):
    day=DATES[1]
    bank=r.engine.open_bank(data,project,day,"train")
    cal=r.engine.original(data,day,"full")
    assert not set(map(tuple,bank.calls[:,1:]))&set(map(tuple,cal[:,1:]))
    idx,labels,_=r.engine.labelled(data,project,day,bank.calls)
    assert len(idx)==len(labels)
    good=labels>0
    truth=(labels[good]==2).astype(int)
    calls=bank.calls[idx[good]]
    feat=student_features(calls,SHORT.instrument(r,project,data,day,calls[:,1:].astype(int)))
    coh, sources=sample_teacher(data,project,r,calls,cache)
    ready=np.isfinite(feat).all(1) & (coh>0)
    x, y, c=feat[ready],truth[ready],coh[ready]
    if min(np.bincount(y,minlength=2))<10:
        raise ValueError("insufficient supported known identity for teacher contrast")
    m=x.mean(0)
    sd=np.maximum(x.std(0),.125)
    x=(x-m)/sd
    fitted_coh, teacher_steps=fitted_model(c[:,None],y,y)
    soft=expit(fitted_coh[0]+fitted_coh[1]*c)
    wrong=donors(y,calls[ready,0])
    pars,steps={},{}
    alternatives=(y,.5*(y+soft),.5*(y+soft[wrong]))
    for name,target in zip(ARMS[1:],alternatives,strict=True):
        pars[name],steps[name]=fitted_model(x,y,target)
    h=lambda v:sha256(np.asarray(v,dtype="<f8").tobytes()).hexdigest()
    receipt=dict(day=day,ship=int(y.sum()),nonship=int((y==0).sum()),labels_before_common=int(len(ready)),
                 raw_param_digest={key:h(v) for key,v in pars.items()},steps=steps,mean=m.tolist(),scale=sd.tolist(),
                 teacher_steps=teacher_steps,teacher_coh_ship_auc=float(roc_auc_score(y,soft)),
                 teacher_coefficient_sign=int(np.sign(fitted_coh[1])),teacher_donor_moved=int(np.sum(wrong!=np.arange(len(y)))),
                 focus_or_coherence_read_on_late=False,tiles=sources)
    print("Fit",receipt["ship"],receipt["nonship"],"known, teacher AUC",receipt["teacher_coh_ship_auc"],flush=True)
    return pars,m,sd,receipt


def predict(z,m,sd,pars):
    good=np.isfinite(z).all(1)
    out={}
    q=(z[good]-m)/sd
    for name,param in pars.items():
        vals=np.zeros(len(z))
        vals[good]=np.tanh(q@param[1:]+param[0])
        out[name]=vals
    return out


def rank(r,frames,pred,arm,w):
    marked={}
    for day,(graph,calls,_) in frames.items():
        changed=calls.copy()
        if w:
            changed[:,0] += w*pred[day][arm]
        marked[day]=graph.mark(changed)
    return r.engine.rank_inputs(marked)


def choose(r,cfar,frames,pred):
    api=r.engine.earlier_score
    n,area=r.engine.EXPECTED_TRAIN_AND_LOCK
    base=api.snapshot(rank(r,frames,pred,"original",0.),r.CUT,n,area)
    assert [base["days"][d]["tp"] for d in DATES[:2]]==[22,49]
    methods={}
    for arm in ARMS:
        options=[]
        for w in (WIDTHS if arm!="original" else (0.,)):
            rows=rank(r,frames,pred,arm,w)
            cut=min(cfar.prefix_metrics({d:rows[d]},day["tp"])[1] for d,day in base["days"].items())
            hi=api.snapshot(rows,cut,n,area)
            strict=api.snapshot(rows,api.summarize(rows,n,area)["area_precision90"],n,area)
            options.append(dict(width=w,high=hi,strict=strict))
        high=min(options,key=lambda d:(d["high"]["fp"],d["width"]))
        pool=[o for o in options if o["strict"] is not None]
        strict=min(pool,key=lambda o:(-o["strict"]["tp"],o["strict"]["fp"],o["width"])) if pool else None
        methods[arm]=dict(high=dict(width=high["width"],point=high["high"]),
                          strict=None if strict is None else dict(width=strict["width"],point=strict["strict"]),
                          trials=options)
    return methods


def classify_known(r,cfar,data,scope,frames,pred):
    hi={d:calls[calls[:,0]>=r.CUT] for d,(_,calls,_) in frames.items()}
    result={}
    for d,(graph,calls,z) in frames.items():
        high=hi[d]
        cfar_scores,_=cfar.measure(r,data,d,{scope:high})
        out=[]
        for i,(_,role,_,idx) in enumerate(graph.mark(high)):
            assert np.array_equal(calls[idx,1:],high[i,1:])
            if role in ("tp","explicit_nonship") and np.isfinite(z[idx]).all():
                out.append((idx,role=="tp",np.isfinite(cfar_scores[scope][i]).all()))
        result[d]=out
    groups={}
    for spec in ("all_supported","short_only"):
        labels=[]
        scores={a:[] for a in ARMS}
        details={}
        for d,rows in result.items():
            known=[(i,y) for i,y,legacy in rows if spec=="all_supported" or not legacy]
            target=np.array([y for _,y in known],bool)
            positions=[i for i,_ in known]
            labels.extend(target)
            signals={"original":frames[d][1][:,0],**pred[d]}
            def auc(t,x):
                return float(roc_auc_score(t,x)) if len(set(t))==2 else None
            details[d]=dict(ship=int(target.sum()),nonship=len(target)-int(target.sum()),
                            auc={name:auc(target,arr[positions]) for name,arr in signals.items()})
            for name,arr in signals.items():
                scores[name].extend(arr[positions])
        n_ship=int(np.count_nonzero(labels))
        groups[spec]=dict(ship=n_ship,nonship=len(labels)-n_ship,days=details,
                          pooled_auc={name:auc(labels,s) for name,s in scores.items()})
    return groups


def report(r,cfar,data,scope,frames,pred,methods,n,area):
    api=r.engine.earlier_score
    target=ceil(.8*n)
    table={}
    for arm,m in methods.items():
        selected={}
        for key in ("high","strict"):
            c=m[key]
            if c is None:
                selected[key]=None
                continue
            rows=rank(r,frames,pred,arm,c["width"])
            q=api.summarize(rows,n,area)
            selected[key]=dict(width=c["width"],frozen=api.snapshot(rows,c["point"]["threshold"],n,area),
                               matched=SHORT.matched(r,cfar,rows,target,n,area),
                               area_limit=api.snapshot(rows,q["area"],n,area),
                               strict_limit=api.snapshot(rows,q["area_precision90"],n,area))
        table[arm]=selected
    return dict(ships=n,area_km2=area,methods=table,known_at_original_high=classify_known(r,cfar,data,scope,frames,pred))


def run(project,data,folder,reuse_lock=False,cache=None):
    sys.path[:0]=[str(project/s) for s in ("tools_local","power_rd_projection","local_rd_input","")]
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    pars,m,sd,receipt=fit(r,project,data,cache)

    def stage(day,scopes):
        base=SHORT.prepare(r,cfar,project,data,day,scopes)
        return {s:(g,c,student_features(c,z)) for s,(g,c,z) in base.items()}

    early={d:stage(d,("full",))["full"] for d in DATES[:2]}
    age={d:predict(z,m,sd,pars) for d,(_,_,z) in early.items()}
    rules=choose(r,cfar,early,age)
    locked=dict(protocol=SHORT.digest(HERE/"PROTOCOL_ZH.md"),
                training=receipt,rules=rules,late_read_before_freeze=False,formal_confirmation_scored=False)
    if reuse_lock:
        assert (folder/"lock.json").read_text(encoding="utf-8")==json.dumps(locked,indent=2,allow_nan=False)+"\n"
    else:
        r.engine.save(folder/"lock.json",locked)
    print("July frozen", {a:(v["high"]["width"],v["strict"] and v["strict"]["width"]) for a,v in rules.items()},flush=True)
    late={d:stage(d,tuple(r.engine.SCOPES)) for d in DATES[2:]}
    outputs={}
    for scope,(area,n) in r.engine.SCOPES.items():
        frame={d:items[scope] for d,items in late.items()}
        run_scores={d:predict(z,m,sd,pars) for d,(_,_,z) in frame.items()}
        outputs[scope]=report(r,cfar,data,scope,frame,run_scores,rules,n,area)
    x=outputs["full"]["methods"]["original"]["high"]["frozen"]
    assert x["tp"]==136
    r.engine.save(folder/"results.json",dict(lock_sha256=SHORT.digest(folder/"lock.json"),scopes=outputs,
                                           formal_confirmation_scored=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--tile-cache",type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--complete",action="store_true")
    a=parser.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="verify_coherence_teacher_") as folder:
            root=Path(folder)
            run(a.project,a.data,root,cache=a.tile_cache)
            names=("lock.json","results.json")
            assert all((root/n).read_bytes()==(HERE/n).read_bytes() for n in names)
        (HERE/"verification.json").write_text(json.dumps(
            dict(byte_exact={n:SHORT.digest(HERE/n) for n in names},formal_confirmation_scored=False),
            indent=2)+"\n",encoding="utf-8")
    elif a.complete:
        assert (HERE/"lock.json").exists() and not (HERE/"results.json").exists()
        run(a.project,a.data,HERE,reuse_lock=True,cache=a.tile_cache)
    else:
        assert not (HERE/"lock.json").exists()
        run(a.project,a.data,HERE,cache=a.tile_cache)

