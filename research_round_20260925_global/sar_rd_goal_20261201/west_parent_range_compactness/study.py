"""Measure local native range compactness along an observed Doppler line."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PARENT = PUBLIC/"west_short_vh_parent_support"
PRIOR = PUBLIC/"west_native_pulse_influence"
UPSTREAM = PUBLIC/"west_existing_gate_stack"
N = (64,32,16,8)
COL = np.arange(-2,3)
FFT = 128
ARMS = ("same_frequency","side_minus_32","side_plus_32","broadband")
MODES = ("only64","adaptive")
LEVELS = (-6,-3,0,3,6,9)
FILES = ("lock.json","results.json")


def contrast(signal):
    raw = np.asarray(signal,dtype=np.complex128)
    rows, width, count = raw.shape
    if width not in N or count!=5 or not np.isfinite(raw).all():
        raise ValueError("Unregistered physical short aperture")
    hann = np.hanning(width)[None,:,None]
    spec = abs(np.fft.fft(raw*hann,n=FFT,axis=1))**2
    center = spec[:,:,1:4].max(2)
    freq = center.argmax(1)
    side = spec[:,:,[0,4]].mean(2)
    row = np.arange(rows)
    signal_value = center[row,freq]
    total = spec.sum(1)
    cap = total.mean(1)*1e-12
    if np.any(cap<=0):
        raise ValueError("No observed spectral energy")
    reads = [10*np.log10(np.maximum(signal_value,cap)/np.maximum(side[row,(freq+n)%FFT],cap))
             for n in (0,-32,32)]
    reads.append(10*np.log10(np.maximum(total[:,1:4].max(1),cap)/np.maximum(total[:,[0,4]].mean(1),cap)))
    return np.column_stack(reads)


def sample(geo, parent, t, x):
    original = geo.valid(t[:,:,None],x[:,None,:])
    wider = parent(geo,t[:,:,None],x[:,None,:])
    return original.all((1,2))|wider.all((1,2))


def measure(loader,parent,r,project,data,day,calls):
    count = len(calls)
    views = np.full((count,len(N),len(ARMS)),np.nan)
    room = np.full((count,len(N)),-np.inf)
    if not count:
        return views
    xy,lon,lat,zone = loader["ground_positions"](r,project,data,day,calls[:,1:].astype(int))
    src = loader["BASE"].source_dir(project,day)
    for raw,geo,ids,row,center,x in loader["chip_centers"](r,src,day,xy,lon,lat,zone):
        neighbors = x[:,None]+COL
        for j,w in enumerate(N):
            t = center[:,None]+np.arange(-w//2,w//2)
            margin = np.minimum.reduce((row,511-row,t[:,0],len(raw)-1-t[:,-1],
                                        neighbors[:,0],raw.shape[1]-1-neighbors[:,-1]))
            each = np.flatnonzero((margin>=0)&(margin>room[ids,j]))
            for begin in range(0,len(each),64):
                i = each[begin:begin+64]
                admitted = (parent(geo,t[i,:,None],neighbors[i,None,:]).all((1,2)) if w==8
                            else sample(geo,parent,t[i],neighbors[i]))
                i = i[admitted]
                values = raw[t[i,:,None],neighbors[i,None,:]]
                center_track = values[:,:,2].reshape(len(i),2,w//2)
                real = (np.isfinite(values).all((1,2)) & (abs(center_track[:,:,1:-1])>0).any(2).all(1)
                        & (abs(values[:,:,0])>0).any(1)&(abs(values[:,:,4])>0).any(1))
                ii = i[real]
                if len(ii):
                    views[ids[ii],j] = contrast(values[real])
                    room[ids[ii],j] = margin[ii]
    assert np.array_equal(np.isfinite(views).all(2),np.isfinite(room))
    return views


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(common, features, graph, calls, ceiling, check):
    live = np.isfinite(features).all(2)
    display = features[np.arange(len(calls)),live.argmax(1)]
    assert np.array_equal(np.isfinite(display).all(1),live.any(1))
    if np.any(live & ~ceiling):
        raise ValueError("Multi-track evidence admitted a center with invalid support")
    done = np.zeros(len(calls),bool)
    kinds = {m[3]:m[1] for m in graph.mark(calls)}
    labels = np.array([kinds[graph.order[tuple(c[1:])]] for c in calls])
    study = {}
    for j,w in enumerate(N):
        here = live[:,j]&~done
        known = here & np.isin(labels,("tp","explicit_nonship"))
        done|=here
        if done.sum()>sum(check[str(w)]["parent_with_original_cum"].values()):
            raise ValueError("Five-column support exceeds published single-track support")
        study[w] = dict(by_role=dict(Counter(labels[here])),
                   known_AUC={a:common["auc"](features[known,j,k],labels[known]=="tp")
                              for k,a in enumerate(ARMS)})
    study["missing"] = dict(by_role=dict(Counter(labels[~done])))
    return {"only64":features[:,0],"adaptive":display},study,done


def observe(folder,common,parents,project,data,phase,r,cfar,frames,cutoffs,number,area):
    cut = cutoffs["stacked"]
    early = phase=="calibration"
    old = read(PARENT/FILES[not early])
    ledgers, support, original, ideal = {},{},{},{}
    check = common["reader"]()
    for day,(graph,scores,masks) in frames.items():
        values = scores["stacked"]
        high = values[(values[:,0]>=cut)&~masks["either"]]
        previous = parents["support"](common,r,project,data,day,high)
        status = previous.any(2)
        status[:,3] = previous[:,3,1]
        grades = measure(check,parents["parent_sample"],r,project,data,day,high)
        design,support[day],has = summarize(common,grades,graph,high,status,old["support"][day])
        original[day] = graph.mark(high)
        can_remove = np.array([not refs and role in ("explicit_nonship","unmatched")
                     for refs,role in (graph.neighbors[graph.order[tuple(c[1:])]] for c in high)])
        ideal[day] = graph.mark(high[~(has&can_remove)])
        ledgers[day] = graph,high,design
        print(phase,day,{w:sum(v["by_role"].values()) for w,v in support[day].items()},flush=True)
    score = common["score"]
    baseline = score(r,cfar,original,original,cut,number,area)
    if baseline!=old["baseline"]:
        raise ValueError("Prior operating point changed")
    methods = {}
    for m in MODES:
        methods[m] = {}
        for j,a in enumerate(ARMS):
            choices = []
            for threshold in LEVELS:
                marks = {d:g.mark(x[~(v[m][:,j]<threshold)]) for d,(g,x,v) in ledgers.items()}
                choices.append(dict(limit=threshold,**score(r,cfar,marks,original,cut,number,area)))
            methods[m][a] = choices
    output = dict(baseline=baseline,support=support,raw_methods=methods,
                  ideal_delete_observed_no_ship_edge=score(r,cfar,ideal,original,cut,number,area),
                  protocol_sha256=sha(HERE/"PROTOCOL_ZH.md"),prior_sha256=sha(PARENT/FILES[not early]),
                  formal_confirmation_scored=False)
    if early:
        chosen = {m:{a:common["choose"](v,baseline,"maximum_loss") for a,v in y.items()} for m,y in methods.items()}
        output.update(selected=chosen,late_opened_before_lock=False)
        print("Selected on July",chosen,flush=True)
    else:
        lock = folder/FILES[0]
        chosen = read(lock)["selected"]
        output.update(lock_sha256=sha(lock),frozen={m:{a:baseline if i is None else methods[m][a][i]
                                                    for a,i in info.items()} for m,info in chosen.items()})
    r.engine.save(folder/FILES[not early],output)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    if any((HERE/n).exists()!=args.verify for n in FILES):
        raise FileExistsError("Check ordinary results")
    common = runpy.run_path(str(PRIOR/"study.py"))
    parents = runpy.run_path(str(PARENT/"study.py"))
    stack = runpy.run_path(str(UPSTREAM/"study.py"))["run"]
    with TemporaryDirectory(prefix="west_parent_range_",dir=args.data) as temp:
        f = Path(temp)
        stack(args.project,args.data,f,observer=lambda *v:observe(f,common,parents,args.project,args.data,*v))
        for name in FILES:
            path = f/name
            if args.verify:
                assert path.read_bytes()==(HERE/name).read_bytes()
            else:
                path.replace(HERE/name)
        if args.verify:
            state = dict(byte_exact={n:sha(f/n) for n in FILES},formal_confirmation_scored=False)
            (HERE/"verification.json").write_text(json.dumps(state,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
