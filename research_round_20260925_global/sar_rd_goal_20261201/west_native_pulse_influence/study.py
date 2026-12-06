"""Measure fixed-carrier sensitivity to phase-preserving clipping of native VH pulses."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
UPSTREAM = PUBLIC / "west_existing_gate_stack"
READER = PUBLIC / "west_short_vh_guard_iq_prediction" / "guard_iq.py"
OUT = ("lock.json", "results.json")
N = 64
FFT = 128
TIME = np.arange(N)
HANN = np.hanning(N)
SHIFT = 17
Q = .75
ARMS = ("original", "actual_clip", "shift_minus", "shift_plus")
ROLES = ("tp", "explicit_nonship", "unmatched", "duplicate", "ignored")
LIMITS = {"minimum_concentration": (.10, .20, .30, .40, .50),
          "maximum_loss": (.015, .030, .060, .120)}


def influence(x):
    weights = HANN[None, :]
    x = np.asarray(x, dtype=np.complex128)
    if (x.ndim != 2 or x.shape[1] != N
            or not np.isfinite(x).all()
            or np.any((np.square(abs(x)) @ weights.ravel()) <= 0.)):
        raise ValueError("Expected finite nonzero rows of 64 genuinely sampled pulses")
    magnitude = abs(x)
    cap = np.quantile(magnitude, Q, axis=1, keepdims=True)
    cap_scale = np.divide(cap, magnitude, out=np.ones_like(magnitude), where=magnitude>0.)
    cap_scale = np.minimum(1., cap_scale)
    fixed = np.argmax(abs(np.fft.fft(x*weights, n=FFT, axis=1))**2, axis=1)
    demod = np.exp(-2j*np.pi*fixed[:, None]*TIME[None, :]/FFT)
    forms = (x, x*cap_scale, x*np.roll(cap_scale,-SHIFT,axis=1), x*np.roll(cap_scale,SHIFT,axis=1))
    result = []
    for values in forms:
        num = abs(np.sum(values*demod*weights,axis=1))**2
        den = weights.sum()*np.sum(abs(values)**2*weights,axis=1)
        result.append(np.divide(num,den,out=np.zeros_like(num),where=den>0.))
    return np.clip(np.column_stack(result),0.,1.)


@lru_cache
def reader():
    return runpy.run_path(str(READER))


def measure(r, project, data, day, high):
    if len(high) == 0:
        return np.empty((0,len(ARMS)))
    util = reader()
    coords = high[:, 1:].astype(int)
    xy, lon, lat, zone = util["ground_positions"](r, project, data, day, coords)
    src = util["BASE"].source_dir(project, day)
    result = np.full((len(high), len(ARMS)), np.nan)
    matched = np.full(len(high), -np.inf)
    for raw, geo, ids, row, center, x in util["chip_centers"](r, src, day, xy, lon, lat, zone):
        tt = center[:, None] + TIME[None, :] - N//2
        contains = (tt[:,0]>=0)&(tt[:,-1]<len(raw))&(x>=0)&(x<raw.shape[1])
        room = np.minimum.reduce((row, 511-row, tt[:,0], len(raw)-1-tt[:,-1], x, raw.shape[1]-1-x))
        take = np.flatnonzero(contains & (room > matched[ids]))
        for start in range(0,len(take),64):
            j = take[start:start+64]
            j = j[geo.valid(tt[j], x[j,None]).all(axis=1)]
            observed = raw[tt[j], x[j,None]]
            jitter = abs(observed.reshape(len(j),2,N//2))
            enough = np.isfinite(observed).all(axis=1) & (jitter[:,:,1:-1]>0.).any(2).all(1)
            j = j[enough]
            if len(j):
                result[ids[j]] = influence(observed[enough])
                matched[ids[j]] = room[j]
    assert np.array_equal(np.isfinite(result).all(axis=1), np.isfinite(matched))
    return result


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def reject(x, arm, name, limit):
    if name == "minimum_concentration":
        return x[:,arm] < limit
    if name == "maximum_loss":
        return x[:,0]-x[:,arm] > limit
    raise ValueError(name)


def score(r, cfar, markings, initial, cut, n, area):
    rankings = r.engine.rank_inputs(markings)
    api = r.engine.earlier_score
    found = {"point":api.snapshot(rankings,cut,n,area),
             "lost":{day:len({m[2] for m in before if m[1]=="tp"}-{m[2] for m in markings[day] if m[1]=="tp"})
                     for day,before in initial.items()}}
    if n == 165:
        _, at = cfar.prefix_metrics(rankings, (4*n+4)//5)
        found["same132"] = api.snapshot(rankings,at,n,area)
        lim = api.summarize(rankings,n,area)
        found["area_precision90"] = api.snapshot(rankings,lim["area_precision90"],n,area)
    return found


def auc(values, label):
    if not len(label) or label.all() or not label.any():
        return None
    ranks = rankdata(values)
    n = int(label.sum())
    return float((ranks[label].sum()-n*(n+1)/2)/(n*(len(ranks)-n)))


def observed_roles(graph, high, observed):
    has = np.isfinite(observed).all(axis=1)
    labels = {m[3]:m[1] for m in graph.mark(high)}
    rows = [graph.order[tuple(c[1:])] for c in high]
    role = np.array([labels[j] for j in rows])
    known = has & np.isin(role, ("tp", "explicit_nonship"))
    tp = role[known]=="tp"
    fixed = observed[:, 0, None] - observed
    return {"total":len(high),"measured":int(has.sum()),
            "measured_by_role":dict(Counter(role[has].tolist())),
            "unmeasured_by_role":dict(Counter(role[~has].tolist())),
            "quantiles":{k:{arm:
                            np.quantile(observed[has&(role==k),i],[.25,.50,.75]).tolist()
                            for i,arm in enumerate(ARMS)}
                         for k in ROLES if np.any(has&(role==k))},
            "auroc_known_ship_original_score":auc(high[known,0],tp),
            "auroc_known_ship_concentration":{arm:auc(observed[known,i],tp) for i,arm in enumerate(ARMS)},
            "auroc_known_ship_avoid_loss":{arm:auc(-fixed[known,i],tp) for i,arm in enumerate(ARMS) if i>0}}


def choose(cases, baseline, mode):
    votes = [(v["point"]["fp"],v["point"]["breakdown"].get("explicit_nonship",0),
              v["limit"] if mode=="maximum_loss" else -v["limit"], idx)
             for idx,v in enumerate(cases)
             if v["point"]["fp"] < baseline["point"]["fp"] and not any(v["lost"].values())]
    return min(votes)[-1] if votes else None


def observe(folder, project, data, phase, r, cfar, frames, cuts, n, area):
    cut = cuts["stacked"]
    view, support, boundable = {}, {}, {}
    for day,(graph,scores,masks) in frames.items():
        vals = scores["stacked"]
        high = vals[(vals[:,0]>=cut)&(~masks["either"])]
        values = measure(r,project,data,day,high)
        view[day] = graph,high,values
        support[day] = observed_roles(graph,high,values)
        flags = [not refs and role in ("explicit_nonship","unmatched")
                 for refs,role in (graph.neighbors[graph.order[tuple(c[1:])]] for c in high)]
        boundable[day] = graph.mark(high[~(np.asarray(flags)&np.isfinite(values).all(axis=1))])
        print(day,phase,"row support",support[day]["measured"],"/",len(high),flush=True)
    initial = {d:g.mark(v) for d,(g,v,_) in view.items()}
    base = score(r,cfar,initial,initial,cut,n,area)
    diagnostics = {}
    for name,limits in LIMITS.items():
        arms = {}
        for k,arm in enumerate(ARMS):
            if name=="maximum_loss" and k==0:
                continue
            arms[arm] = []
            for lim in limits:
                m = {d:g.mark(v[~reject(values,k,name,lim)]) for d,(g,v,values) in view.items()}
                arms[arm].append(dict(limit=lim,**score(r,cfar,m,initial,cut,n,area)))
        diagnostics[name] = arms
    combination = dict(baseline=base, support=support, diagnostics=diagnostics,
                       ideal_remove_supported_charged_no_ship_edge=score(r,cfar,boundable,initial,cut,n,area),
                       protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"), area_km2=area, references=n,
                       official_confirmation_scored=False)
    is_early = phase=="calibration"
    upstream = read(UPSTREAM/OUT[not is_early])
    reference = upstream["bases" if is_early else "views"]["stacked"]["variants"]["either"]["point"]
    assert reference == base["point"]
    if is_early:
        decisions = {mode:{arm:choose(cases,base,mode) for arm,cases in arms.items()}
                     for mode,arms in diagnostics.items()}
        combination.update(selected=decisions, late_opened_before_lock=False)
        target = folder/OUT[0]
    else:
        lock = folder/OUT[0]
        frozen = {m:{a:base if j is None else diagnostics[m][a][j] for a,j in arms.items()}
                  for m,arms in read(lock)["selected"].items()}
        combination.update(frozen=frozen, lock_sha256=digest(lock))
        decisions = {m:{a:(v["point"]["tp"],v["point"]["fp"]) for a,v in arms.items()}
                     for m,arms in frozen.items()}
        target = folder/OUT[1]
    r.engine.save(target,combination)
    print(phase,decisions,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if any((HERE/n).exists() != args.verify for n in OUT):
        raise FileExistsError("Check the existing ordinary summaries")
    runner = runpy.run_path(str(UPSTREAM/"study.py"))["run"]
    with TemporaryDirectory(prefix="west_pulse_influence_",dir=args.data) as tmp:
        scratch = Path(tmp)
        runner(args.project,args.data,scratch,
               observer=lambda *v: observe(scratch,args.project,args.data,*v))
        for n in OUT:
            source = scratch/n
            if args.verify:
                assert source.read_bytes()==(HERE/n).read_bytes(),n
            else:
                source.replace(HERE/n)
        if args.verify:
            receipt = dict(byte_exact={n:digest(scratch/n) for n in OUT},
                           official_confirmation_scored=False)
            (HERE/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
