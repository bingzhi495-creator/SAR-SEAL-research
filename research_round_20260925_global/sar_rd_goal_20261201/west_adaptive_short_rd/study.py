"""Compare truly disjoint RD carrier readouts with adaptive pulse support."""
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
ANCESTOR = PUBLIC/"west_pulse_support_downshift"
UPSTREAM = PUBLIC/"west_existing_gate_stack"
PRIOR = PUBLIC/"west_native_pulse_influence"
LENGTHS = (64,32,16)
POLICIES = ("only64","longest")
ARMS = ("held_carrier","offset_minus_32","offset_plus_32","full_concentration")
NFFT = 128
LIMITS = (.10,.20,.35,.50,.65,.80)
FILES = ("lock.json","results.json")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def spectral_readout(data):
    data = np.asarray(data,dtype=np.complex128)
    n,w = data.shape
    if w not in LENGTHS or not np.isfinite(data).all():
        raise ValueError("Expected windows with fixed native pulse support")
    halves = data.reshape(n,2,w//2)
    window = np.hanning(w//2)
    window /= np.linalg.norm(window)
    power = abs(np.fft.fft(halves*window,n=NFFT,axis=2))**2
    peak = power.argmax(2)
    strongest = power.max(2)
    if np.any(strongest<=0.):
        raise ValueError("Each observed half needs nonzero Hann-weighted power")
    swapped = peak[:,::-1]
    offsets = (0,-32,32)
    readout = np.column_stack([np.min(
        np.take_along_axis(power,((swapped+offset*np.array([-1,1]))%NFFT)[...,None],axis=2)[...,0]/strongest,axis=1)
        for offset in offsets])
    hann = np.hanning(w)
    total = (abs(data)**2*hann).sum(1)*hann.sum()
    concentration = (abs(np.fft.fft(data*hann,n=NFFT,axis=1))**2).max(1)/total
    return np.clip(np.column_stack((readout,concentration)),0,1)


def measure(shared,r,project,data,day,high):
    m = len(high)
    b = np.full((m,len(LENGTHS)), -np.inf)
    score = np.full((m,len(LENGTHS),len(ARMS)),np.nan)
    if not m:
        return score
    reader = shared["reader"]()
    xy,lon,lat,zone = reader["ground_positions"](r,project,data,day,high[:,1:].astype(int))
    src = reader["BASE"].source_dir(project,day)
    for raw,geo,ids,row,center,x in reader["chip_centers"](r,src,day,xy,lon,lat,zone):
        for j,w in enumerate(LENGTHS):
            tt = center[:,None]+np.arange(-w//2,w//2)
            contains = (tt[:,0]>=0)&(tt[:,-1]<len(raw))&(x>=0)&(x<raw.shape[1])
            room = np.minimum.reduce((row,511-row,tt[:,0],len(raw)-1-tt[:,-1],x,raw.shape[1]-1-x))
            local = np.flatnonzero(contains & (room>b[ids,j]))
            for start in range(0,len(local),64):
                i = local[start:start+64]
                i = i[geo.valid(tt[i],x[i,None]).all(1)]
                matrix = raw[tt[i],x[i,None]]
                halves = matrix.reshape(len(i),2,w//2)
                good = np.isfinite(matrix).all(1) & (abs(halves[:,:,1:-1])>0).any(2).all(1)
                accepted = i[good]
                if not len(accepted):
                    continue
                score[ids[accepted],j] = spectral_readout(matrix[good])
                b[ids[accepted],j] = room[accepted]
    assert np.array_equal(np.isfinite(score).all(2),np.isfinite(b))
    return score


def by_policy(values):
    ok = np.isfinite(values).all(2)
    found = ok.any(1)
    out = values[np.arange(len(values)),ok.argmax(1)]
    assert np.array_equal(np.isfinite(out).all(1),found)
    return dict(only64=values[:,0],longest=out),ok


def describe(shared,graph,high,values,old):
    views, ok = by_policy(values)
    rows = {m[3]:m[1] for m in graph.mark(high)}
    roles = np.array([rows[graph.order[tuple(c[1:])]] for c in high])
    expected = (old["measured64"],old["added_only32"],old["added_only16"],old["without_all_three"])
    masks = (ok[:,0],ok[:,1]&~ok[:,0],ok[:,2]&~ok[:,:2].any(1),~ok.any(1))
    result = {}
    for k,mask in enumerate(masks):
        count = dict(Counter(roles[mask].tolist()))
        if count!=expected[k]:
            raise ValueError("Coverage of actual pulse support no longer agrees with published record")
        name = "missing" if k==3 else str(LENGTHS[k])
        stats = {}
        if k<3:
            observed = values[:,k]
            known = mask & np.isin(roles,("tp","explicit_nonship"))
            for j,arm in enumerate(ARMS):
                stats[arm] = dict(auc_known_ship=shared["auc"](observed[known,j],roles[known]=="tp"),
                    role_quartile={role:np.quantile(observed[mask&(roles==role),j],[.25,.5,.75]).tolist()
                                    for role in ("tp","explicit_nonship","unmatched")
                                    if np.any(mask&(roles==role))})
        result[name] = dict(by_role=count,scores=stats)
    return views,result


def scout(folder, shared, project, data, phase, r, cfar, frames, cuts, n, area):
    early = phase == "calibration"
    cut = cuts["stacked"]
    old = read(ANCESTOR/FILES[not early])
    prepared, support = {}, {}
    for day,(g,scores,masks) in frames.items():
        ranked = scores["stacked"]
        high = ranked[(ranked[:,0]>=cut)&~masks["either"]]
        values = measure(shared,r,project,data,day,high)
        views, details = describe(shared,g,high,values,old["support"][day])
        prepared[day] = g, high, views
        support[day] = details
        print(phase,day,{name:sum(p["by_role"].values()) for name,p in details.items()},flush=True)
    initial = {d:g.mark(x) for d,(g,x,_) in prepared.items()}
    scoring = shared["score"]
    baseline = scoring(r,cfar,initial,initial,cut,n,area)
    assert baseline == old["baseline"]
    sweeps = {}
    for policy in POLICIES:
        sweeps[policy] = {}
        for j,arm in enumerate(ARMS):
            options = []
            for limit in LIMITS:
                current = {d:g.mark(x[~(values[policy][:,j]<limit)])
                           for d,(g,x,values) in prepared.items()}
                options.append(dict(limit=limit,**scoring(r,cfar,current,initial,cut,n,area)))
            sweeps[policy][arm] = options
    payload = dict(baseline=baseline,support=support, options=sweeps, protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                   upstream_sha256=digest(ANCESTOR/FILES[not early]), official_confirmation_scored=False)
    if early:
        chosen = {name:{arm:shared["choose"](checks,baseline,"maximum_loss") for arm,checks in family.items()}
                  for name,family in sweeps.items()}
        payload.update(selected=chosen,late_read_before_lock=False)
        print("July settings:",chosen,flush=True)
    else:
        file = folder/FILES[0]
        chosen = read(file)["selected"]
        inherited = {p:{a:baseline if i is None else sweeps[p][a][i] for a,i in family.items()}
                     for p,family in chosen.items()}
        payload.update(frozen=inherited,lock_sha256=digest(file))
        print("Frozen historical point:",{p:{a:(v["point"]["tp"],v["point"]["fp"]) for a,v in family.items()}
                                          for p,family in inherited.items()},flush=True)
    r.engine.save(folder/FILES[not early],payload)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if any((HERE/name).exists()!=args.verify for name in FILES):
        raise FileExistsError("Check ordinary summary state")
    shared = runpy.run_path(str(PRIOR/"study.py"))
    stack = runpy.run_path(str(UPSTREAM/"study.py"))["run"]
    with TemporaryDirectory(prefix="west_adaptive_short_",dir=args.data) as scratch:
        folder = Path(scratch)
        stack(args.project,args.data,folder,observer=lambda *v:scout(folder,shared,args.project,args.data,*v))
        for name in FILES:
            f = folder/name
            if args.verify:
                assert f.read_bytes()==(HERE/name).read_bytes()
            else:
                f.replace(HERE/name)
        if args.verify:
            result = dict(byte_exact={n:digest(folder/n) for n in FILES},official_confirmation_scored=False)
            (HERE/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
