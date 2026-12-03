"""Bounded Doppler whitening with held-out half-windows on original RD candidates."""
import argparse
from collections import defaultdict
from pathlib import Path
import os
import runpy
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
def native_helpers():
    # These existing research scripts use flat module names. Keep their private
    # imports out of the evaluator's flat namespace.
    initial = set(sys.modules)
    search = sys.path[:]
    source = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", PUBLIC))
    sys.path.insert(0, str(PUBLIC / "west_range_doppler_joint"))
    import axis_features
    sys.path[:] = search
    for name in set(sys.modules)-initial:
        candidate = getattr(sys.modules[name], "__file__", None)
        if candidate and any(Path(candidate).is_relative_to(root) for root in (PUBLIC,source)):
            del sys.modules[name]
    return axis_features


native = native_helpers()
CLOSE, FAR = native.CLOSE, native.FAR
wind = runpy.run_path(str(PUBLIC / "west_wind_conditioned_tail/evaluate.py"))
engine = wind["engine"]
CUT = engine.RD_CUT
ARMS = ("scalar", "local", "wrong_frequency", "wrong_range")
WIDTHS = (0., .125, .25, .5, 1.)
NATIVE = "20200724"
TAPER = np.hanning(32)
BAND = np.arange(-4, 5) % 64
EPS = 1e-25


def measurements(traces):
    """Read native and range-displaced tracks on identical 32-pulse halves."""
    x = traces.reshape(*traces.shape[:-2], 2, 32, 9)
    power = abs(np.fft.fft(x * TAPER[None, None, :, None], n=64, axis=-2))**2
    background = np.median(power[..., FAR], axis=-1)
    smooth = (np.roll(background,-1,axis=-1)+background+np.roll(background,1,axis=-1))/3
    broadband = smooth.mean(-1, keepdims=True)
    spectrum = np.clip((.75*smooth+.25*broadband)/np.maximum(broadband,EPS),.25,4.)
    oppose = spectrum[:,0,::-1]
    wrong = spectrum[:,1,::-1]
    center = power[:,0][...,CLOSE].mean(-1)
    broad_ref = broadband[:,0,::-1]
    level = np.log10((center[...,BAND].mean((-1,-2))+EPS)/(broad_ref.mean((-1,-2))+EPS))
    norm = center[...,BAND] / np.maximum(broad_ref,EPS)
    controls = (np.ones_like(oppose),oppose,np.roll(oppose,12,axis=-1),wrong)
    residuals=[]
    for shape in controls:
        values = norm / shape[...,BAND]
        # Require an excess to be present in both independent pulse halves.
        residuals.append(np.log10(values.max(axis=-1).min(axis=-1)+EPS))
    return np.column_stack((level,*residuals))


def readout(traces):
    values = measurements(traces)
    # tracks expects a trailing shape supplied by the caller.
    return values


def raw_features(data, day, needed):
    scopes = tuple(needed)
    flat = np.vstack([needed[s] for s in scopes]).astype(int)
    unique, inverse = np.unique(flat,axis=0,return_inverse=True)
    files, _ = native.radar.raw_paths(day)
    assignments, geometry = native.choose_crops(day,unique,files)
    jobs = defaultdict(list)
    for i,(key,coord,_) in assignments.items():
        jobs[key].append((i,coord))
    x = np.full((len(unique),5),np.nan)
    for key, rows in jobs.items():
        _,_,vv,vh,_ = files[key]
        channels = [np.load(path,mmap_mode="r",allow_pickle=False) for path in (vv,vh)]
        for start in range(0,len(rows),64):
            ids, coord = zip(*rows[start:start+64])
            ids, coord = np.asarray(ids), np.asarray(coord)
            shift = np.where((unique[ids,0]^unique[ids,1])&1,72,-72)
            recorded = [native.tracks(raw,sensor,coord,shift,readout=readout,readout_shape=(5,))
                        for raw,sensor in zip(channels,geometry[key],strict=True)]
            good = recorded[0][1] & recorded[1][1]
            x[ids[good]] = .5*(recorded[0][0][good]+recorded[1][0][good])
    all_features = x[inverse]
    portions = np.cumsum([0]+[len(needed[s]) for s in scopes])
    return {s:all_features[a:b] for s,a,b in zip(scopes,portions[:-1],portions[1:],strict=True)}


def read_day(data, project, day, scopes, train=False):
    calls = {s: engine.original(data,day,s) for s in scopes if s != "train"}
    if train:
        path=engine.audit.ordinary(data/"rd_local_scale_rank"/f"{day}_features.npz")
        with np.load(path,allow_pickle=False) as bank:
            calls["train"]=bank["train_calls"]
    chosen = {s: np.flatnonzero(a[:,0]>=CUT) for s,a in calls.items()}
    y = None
    if train:
        ix, roles, _ = engine.labelled(data,project,day,calls["train"])
        use = roles > 0
        chosen["train"], y = ix[use], roles[use]
    if day == "20200719":
        values = {s:np.full((len(i),5),np.nan) for s,i in chosen.items()}
    else:
        values = raw_features(data,day,{s:calls[s][i,1:] for s,i in chosen.items()})
    return {s:(calls[s],chosen[s],values[s]) for s in scopes},y


def design(calls, x, j):
    return np.column_stack((calls[:,0], x[:,0], x[:,j+1]))


def fit(frame, y):
    calls, ix, x = frame
    good = np.isfinite(x).all(1)
    y = (y[good]==2)
    counts = np.bincount(y,minlength=2)
    assert min(counts)>0
    weights = len(y)/(2*counts[y.astype(int)])
    models = {}
    for j,name in enumerate(ARMS):
        v = design(calls[ix][good], x[good], j)
        mean, std = v.mean(0),v.std(0).clip(min=.04)
        clf = LogisticRegression(C=.15,solver="lbfgs",tol=1e-9,max_iter=220)
        clf.fit((v-mean)/std,y,sample_weight=weights)
        models[name]=(mean,std,clf)
    return models, {"train_ship":int(counts[1]),"train_explicit_nonship":int(counts[0]),
                    "coefficients_per_arm":4,"ridge_C":.15}


def candidate_frame(data,project,day,scope,frame,models):
    calls, ix, x = frame
    if day in wind["EARLY"]:
        refs,grid = engine.references(project,data,day)
        graph,_ = engine.scene(calls,engine.sphere(calls,grid),refs)
    else:
        origin = engine.audit.origin(data,day,engine.original(data,day,"full"))
        graph = engine.scene_for(calls,engine.audit.references(project,data,day,origin)[scope],origin)
    good = np.isfinite(x).all(1)
    penalties = {}
    for j,(name,(mean,std,clf)) in enumerate(models.items()):
        p = np.zeros(len(ix))
        if good.any():
            v=design(calls[ix][good],x[good],j)
            p[good] = clf.predict_proba((v-mean)/std)[:,0]
        penalties[name]=p
    return calls[ix], graph, penalties, int(good.sum())


def ranked(frames,arm,width):
    marked = {}
    for day,(high,graph,p,_) in frames.items():
        updated=high.copy()
        updated[:,0]-=width*p[arm]
        marked[day]=graph.mark(updated[updated[:,0]>=CUT])
    return engine.rank_inputs(marked)


def replay(frames,arm,width,n,area):
    return engine.earlier_score.snapshot(ranked(frames,arm,width),CUT,n,area)


def diagnostic_frontier(frames,arm,width,n,area):
    rows=ranked(frames,arm,width)
    thresholds=engine.earlier_score.summarize(rows,n,area)
    return {k:engine.earlier_score.snapshot(rows,thresholds[k],n,area)
            for k in ("area","area_precision90","cal_recall80")}


def rollup(data,project):
    early={}
    for day in wind["EARLY"]:
        early[day],y=read_day(data,project,day,("train","full") if day==NATIVE else ("full",),day==NATIVE)
        if day==NATIVE:
            models,training=fit(early[day]["train"],y)
    a={d:candidate_frame(data,project,d,"full",f["full"],models) for d,f in early.items()}
    n,area=engine.EXPECTED_TRAIN_AND_LOCK
    base=replay(a,ARMS[0],0.,n,area)
    targets={d:s.get("tp",0) for d,s in base["days"].items()}
    work={}
    for arm in ARMS:
        probes=[(w,replay(a,arm,w,n,area)) for w in WIDTHS]
        valid=[pair for pair in probes if all(pair[1]["days"].get(d,{}).get("tp",0)>=k for d,k in targets.items())]
        selected=min(valid,key=lambda pair:(pair[1]["fp"],pair[0]))[0]
        work[arm]={"width":selected,"trials":probes}
    lock={"baseline":base,"targets":targets,"models":training,"tests":work,
          "paired_support":{d:f[-1] for d,f in a.items()},"formal_confirmation_scored":False}
    engine.save(HERE/"lock.json",lock)
    print("July reference thresholds saved", {k:v["width"] for k,v in work.items()},flush=True)
    late={}
    for day in wind["LATE"]:
        late[day],_=read_day(data,project,day,tuple(engine.SCOPES))
    out={}
    for scope,(area,n) in engine.SCOPES.items():
        a={d:candidate_frame(data,project,d,scope,m[scope],models) for d,m in late.items()}
        out[scope]={"baseline":replay(a,ARMS[0],0.,n,area),
                    "locked":{k:replay(a,k,v["width"],n,area) for k,v in work.items()},
                    "same_width_half":{k:replay(a,k,.5,n,area) for k in work},
                    "retrospective_baseline":diagnostic_frontier(a,ARMS[0],0.,n,area),
                    "retrospective_locked":{k:diagnostic_frontier(a,k,v["width"],n,area) for k,v in work.items()},
                    "paired_support":{d:f[-1] for d,f in a.items()},
                    "extra_budget":int(area//1000)}
    return {"scopes":out,"formal_confirmation_scored":False}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("project",type=Path)
    args=cli.parse_args()
    engine.save(HERE/"results.json",rollup(args.data,args.project))
