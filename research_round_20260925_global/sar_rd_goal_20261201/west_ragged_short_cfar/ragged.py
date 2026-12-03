"""Test frequency-specific CFAR on ragged, genuinely measured short VH side tracks."""
import argparse
import json
from math import ceil
from pathlib import Path
import re
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parent
sys.path.insert(0,str(PUBLIC/"west_short_vh_support"))
from short_support import BASE,DATES,window_parts

ARM=("narrow","ragged_wide","frequency","wrong_frequency")
WIDTHS=(0.,.25,.5,1.)
CORE=np.arange(-8,9)
SIDES=np.r_[np.arange(-32,-8),np.arange(9,33)]
TAPER=np.hanning(64)[None,:,None]


def aperture(x):
    return abs(np.fft.fft(x*TAPER,axis=1,norm="ortho"))**2


def contrast(core, side):
    power=aperture(core)
    unit=power.mean(axis=(1,2),keepdims=True)
    assert (unit>0).all()
    def limit(p):
        return np.clip(p/unit,10**-2.4,10**2.4)
    signal=limit(power)
    outer=limit(aperture(side)) if side.shape[2] else np.empty((len(core),64,0))
    inner=signal[:,:,abs(CORE)>=6]
    bg=np.concatenate((inner,outer),axis=2)
    mean=uniform_filter1d(uniform_filter1d(signal,3,axis=1,mode="wrap"),3,axis=2,mode="nearest")
    maxp=mean[:,:,abs(CORE)<=4].max(axis=2)
    denom=np.quantile(np.concatenate([np.roll(bg,k,axis=1) for k in range(-2,3)],axis=2),.75,axis=2)
    ratios=np.column_stack((
        maxp.max(axis=1)/np.quantile(inner,.75,axis=(1,2)),
        maxp.max(axis=1)/np.quantile(bg,.75,axis=(1,2)),
        (maxp/denom).max(axis=1),
        (maxp/np.roll(denom,17,axis=1)).max(axis=1)))
    return 10*np.log10(ratios)


def read_side_tracks(raw,geo,t,x,xx):
    tests=geo.valid(t[:,:,None],xx[:,None,:]).all(axis=1)
    out=np.empty((len(t),4))
    counts=np.empty(len(t),dtype=int)
    core=raw[t[:,:,None],(x[:,None]+CORE)[:,None,:]]
    for count in np.unique(tests.sum(axis=1)):
        choice=np.flatnonzero(tests.sum(axis=1)==count)
        columns=xx[choice][tests[choice]].reshape(len(choice),count)
        sides=raw[t[choice,:,None],columns[:,None,:]]
        finite=np.isfinite(sides).all(axis=1)
        for k in np.unique(finite.sum(axis=1)):
            q=np.flatnonzero(finite.sum(axis=1)==k)
            val=sides[q].transpose(0,2,1)[finite[q]].reshape(len(q),k,64).transpose(0,2,1)
            target=choice[q]
            out[target]=contrast(core[target],val)
            counts[target]=k+6
    return out,counts


def observe(r,project,data,day,positions):
    xy,lon,lat,zone,utm=BASE.geometry_on_ground(r,project,data,day,positions)
    tree=cKDTree(xy)
    radar=r.native.radar
    pattern=re.compile(radar.PATTERN.pattern.replace("(s1a)", "(s1[ab])"))
    value=np.full((len(positions),4),np.nan)
    tracks=np.zeros(len(positions),int)
    margin=np.full(len(positions),-np.inf)
    for path in sorted(BASE.source_dir(project,day).glob("*-vh-*-VD_*_rescaled.npy")):
        label=pattern.fullmatch(path.name)
        assert label is not None
        head=ElementTree.parse(path.with_name(f"DB_OPENSAR_VD_{label[7]}.xml")).getroot()
        assert head.findtext("SARData/SARProduct").split("_")[5][:8]==day
        raw=np.load(path,mmap_mode="r",allow_pickle=False)
        assert raw.ndim==2 and raw.shape[1]==512 and raw.dtype==np.complex64
        prm=radar.sensor_parameters(head,radar.SAFE[1],len(raw))
        geo=prm[0]
        corners=utm(geo.longitudes,geo.latitudes,zone)
        middle=corners.mean(0)
        ids=np.array(tree.query_ball_point(middle,np.linalg.norm(corners-middle,axis=1).max()+100),int)
        if not ids.size:
            continue
        y,x=radar.inverse_bilinear(geo,lat[ids],lon[ids])
        inside=(y>=0)&(y<=511)&(x>=0)&(x<=511)
        ids,y,x=ids[inside],y[inside],x[inside]
        if not ids.size:
            continue
        c=np.rint(geo.pulse(y)+.5).astype(int)
        x=np.rint(radar.phase_coordinates(prm,c-.5,y,x)[0]).astype(int)
        ok=geo.valid(c,x)
        ids,y,c,x=ids[ok],y[ok],c[ok],x[ok]
        tt,xx,_,_,present=window_parts(geo,c,x,64,17)
        room=np.minimum.reduce((y,511-y,c-32,len(raw)-c-32,x-8,503-x))
        picked=np.flatnonzero(present&(room>margin[ids]))
        for start in range(0,len(picked),32):
            selected=picked[start:start+32]
            core=raw[tt[selected,:,None],xx[selected,None,:]]
            good=np.isfinite(core).all(axis=(1,2)) & np.any(core[:,1:-1]!=0,axis=(1,2))
            selected=selected[good]
            if selected.size:
                i=ids[selected]
                power,n=read_side_tracks(raw,geo,tt[selected],x[selected],x[selected,None]+SIDES)
                value[i],tracks[i],margin[i]=power,n,room[selected]
    return value,tracks


def make_frames(r,cfar,project,data,day,scopes):
    o={s:r.engine.original(data,day,s) for s in scopes}
    p,inv=np.unique(np.vstack([x[:,1:] for x in o.values()]).astype(int),axis=0,return_inverse=True)
    z,count=observe(r,project,data,day,p)
    frames={}
    start=0
    for s,a in o.items():
        i=inv[start:start+len(a)]
        np.testing.assert_array_equal(a[:,1:],p[i])
        graph,_,_=cfar.attach(r,data,project,day,s,(a,a,None),day in DATES[:2])
        frames[s]=(graph,a,z[i],count[i])
        start+=len(a)
    print(day, "short support", np.isfinite(z[:,0]).sum(), "ragged side >6", (count>6).sum(),flush=True)
    return frames


def rank(r,frames,arm,w,scale):
    mapped={}
    for date,(graph,original,x,_) in frames.items():
        q=original.copy()
        if arm!="original":
            j=ARM.index(arm)
            a=np.isfinite(x[:,j])
            q[a,0]+=w*np.tanh((x[a,j]-scale[0][j])/scale[1][j])
        mapped[date]=graph.mark(q)
    return r.engine.rank_inputs(mapped)


def freeze(r,cfar,frames):
    api=r.engine.earlier_score
    n,area=r.engine.EXPECTED_TRAIN_AND_LOCK
    zz=np.concatenate([z[a[:,0]>=r.CUT] for _,a,z,_ in frames.values()])
    q1,mid,q3=np.quantile(zz[np.isfinite(zz).all(1)],[.25,.5,.75],axis=0)
    scale=[mid.tolist(),np.maximum(q3-q1,.125).tolist()]
    base=api.snapshot(rank(r,frames,"original",0.,scale),r.CUT,n,area)
    assert [base["days"][d]["tp"] for d in DATES[:2]]==[22,49]
    methods={}
    for arm in ("original",*ARM):
        trials=[]
        for width in WIDTHS if arm!="original" else (0.,):
            rows=rank(r,frames,arm,width,scale)
            t=min(cfar.prefix_metrics({d:rows[d]},q["tp"])[1] for d,q in base["days"].items())
            high=api.snapshot(rows,t,n,area)
            strict=api.snapshot(rows,api.summarize(rows,n,area)["area_precision90"],n,area)
            trials.append(dict(width=width,high=high,strict=strict))
        high=min(trials,key=lambda x:(x["high"]["fp"],x["width"]))
        eligible=[x for x in trials if x["strict"] is not None]
        strict=min(eligible,key=lambda x:(-x["strict"]["tp"],x["strict"]["fp"],x["width"]),default=None)
        methods[arm]={"high":{"width":high["width"],"frozen":high["high"]},
                      "strict":None if strict is None else {"width":strict["width"],"frozen":strict["strict"]},
                      "trials":trials}
    return dict(protocol=BASE.digest(HERE/"PROTOCOL_ZH.md"),scale=scale,original_high=base,
                arms=methods,late_read_before_freeze=False,formal_confirmation_scored=False)


def performance(r,cfar,data,frames,scope,n,area,lock):
    api=r.engine.earlier_score
    scale=lock["scale"]
    original=api.snapshot(rank(r,frames,"original",0.,scale),r.CUT,n,area)
    variants={}
    for arm,cal in lock["arms"].items():
        arms={}
        for key in ("high","strict"):
            choice=cal[key]
            if choice is None:
                arms[key]=None
                continue
            rows=rank(r,frames,arm,choice["width"],scale)
            cuts=api.summarize(rows,n,area)
            arms[key]=dict(width=choice["width"],frozen=api.snapshot(rows,choice["frozen"]["threshold"],n,area),
                           same80=BASE.matched(r,cfar,rows,ceil(.8*n),n,area),
                           area_limit=api.snapshot(rows,cuts["area"],n,area),
                           strict_limit=api.snapshot(rows,cuts["area_precision90"],n,area))
        variants[arm]=arms
    record={}
    for day,(graph,calls,z,c) in frames.items():
        high=calls[calls[:,0]>=r.CUT]
        cf,_=cfar.measure(r,data,day,{scope:high})
        decisions=graph.mark(high)
        assert all(np.array_equal(calls[i,1:],v[1:]) for (_,_,_,i),v in zip(decisions,high,strict=True))
        has_cfar=np.isfinite(cf[scope]).all(1)
        cases=[]
        for j,(_,role,_,i) in enumerate(decisions):
            if role in ("tp","explicit_nonship") and np.isfinite(z[i]).all():
                cases.append((i, role=="tp", bool(has_cfar[j])))
        record[day]=cases
    detected={}
    for key in ("short_only","all_supported"):
        xs,ys,ns=[],[],[]
        per={}
        for day,cases in record.items():
            _,calls,z,count=frames[day]
            kept=[(i,y) for i,y,legacy in cases if key=="all_supported" or not legacy]
            i=np.array([i for i,_ in kept],int)
            y=np.array([y for _,y in kept],bool)
            x=np.column_stack((calls[i,0],z[i]))
            xs.append(x)
            ys.append(y)
            ns.append(count[i])
            per[day]=dict(ships=int(y.sum()),confirmed_nonships=len(y)-int(y.sum()),
                          auc=None if len(np.unique(y))!=2 else {
                              a:float(roc_auc_score(y,v)) for a,v in zip(("original",*ARM),x.T,strict=True)})
        x,y,k=np.vstack(xs),np.concatenate(ys),np.concatenate(ns)
        detected[key]=dict(ships=int(y.sum()),confirmed_nonships=len(y)-int(y.sum()),
                           q25_q50_q75_side_tracks=np.quantile(k,[.25,.5,.75]).tolist() if len(k) else None,
                           auc=None if len(np.unique(y))!=2 else {a:float(roc_auc_score(y,v))
                               for a,v in zip(("original",*ARM),x.T,strict=True)},days=per)
    return dict(reference_ships=n,area_km2=area,original_nominal=original,arms=variants,known_at_high=detected)


def run(project,data,out):
    sys.path[:0]=[str(project/s) for s in ("tools_local","power_rd_projection","local_rd_input","")]
    r=SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar=SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    assert tuple(r.wind["EARLY"])+tuple(r.wind["LATE"])==DATES
    early={d:make_frames(r,cfar,project,data,d,("full",))["full"] for d in DATES[:2]}
    lock=freeze(r,cfar,early)
    r.engine.save(out/"lock.json",lock)
    print("July frozen", {a:(p["high"]["width"],p["strict"] and p["strict"]["width"])
                         for a,p in lock["arms"].items()},flush=True)
    late={d:make_frames(r,cfar,project,data,d,tuple(r.engine.SCOPES)) for d in DATES[2:]}
    result={s:performance(r,cfar,data,{d:q[s] for d,q in late.items()},s,n,area,lock)
            for s,(area,n) in r.engine.SCOPES.items()}
    o=result["full"]["original_nominal"]
    assert (o["tp"],o["fp"])==(136,631)
    assert result["full"]["known_at_high"]["short_only"]["ships"]==21
    assert result["full"]["known_at_high"]["short_only"]["confirmed_nonships"]==15
    r.engine.save(out/"results.json",dict(scopes=result,lock_sha256=BASE.digest(out/"lock.json"),
                                           formal_confirmation_scored=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    if a.verify:
        with TemporaryDirectory(prefix="verify_short_ragged_cfar_") as root:
            q=Path(root)
            run(a.project,a.data,q)
            names=("lock.json","results.json")
            assert all((q/n).read_bytes()==(HERE/n).read_bytes() for n in names)
        (HERE/"verification.json").write_text(json.dumps(
            dict(byte_exact={n:BASE.digest(HERE/n) for n in names},formal_confirmation_scored=False),
            indent=2)+"\n",encoding="utf-8")
    else:
        assert not (HERE/"lock.json").exists()
        run(a.project,a.data,HERE)

