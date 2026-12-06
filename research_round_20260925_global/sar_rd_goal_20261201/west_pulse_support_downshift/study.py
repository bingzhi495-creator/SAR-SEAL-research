"""Check real short single-track VH support of the strong West detector."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
BASE = PUBLIC/"west_native_pulse_influence"
UPSTREAM = PUBLIC/"west_existing_gate_stack"
LENGTHS = (64, 32, 16)
FILES = ("lock.json", "results.json")


def full_and_finite(raw, valid, center, x, width):
    if width<4 or width % 2:
        raise ValueError("Odd or too short pulse window")
    tt = center[:,None]+np.arange(-width//2,width//2)
    inside = ((tt[:,0]>=0)&(tt[:,-1]<len(raw))&(x>=0)&(x<raw.shape[1]))
    ix = np.flatnonzero(inside)
    ix = ix[valid(tt[ix],x[ix,None]).all(1)]
    traces = raw[tt[ix],x[ix,None]]
    halves = traces.reshape((len(ix),2,width//2))
    actual = np.isfinite(traces).all(1)&(abs(halves[:,:,1:-1])>0).any(2).all(1)
    retained = np.zeros(len(center), bool)
    retained[ix[actual]] = True
    return retained


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def supports(shared, r, project, data, day, high):
    prior = shared["measure"](r,project,data,day,high)
    ready = np.isfinite(prior).all(1)
    missing = np.flatnonzero(~ready)
    reader = shared["reader"]()
    xy,lon,lat,zone = reader["ground_positions"](r,project,data,day,high[missing,1:].astype(int))
    src = reader["BASE"].source_dir(project,day)
    centered = np.zeros(len(missing),bool)
    widths = np.zeros((len(missing),2),bool)
    for raw,geo,ids,_,center,x in reader["chip_centers"](r,src,day,xy,lon,lat,zone):
        in_raw = (center>=0)&(center<len(raw))&(x>=0)&(x<raw.shape[1])
        ok = np.flatnonzero(in_raw)
        live = geo.valid(center[ok],x[ok])&np.isfinite(raw[center[ok],x[ok]])
        centered[ids[ok[live]]] = True
        for j,w in enumerate(LENGTHS[1:]):
            use = np.flatnonzero(~widths[ids,j])
            measured = full_and_finite(raw,geo.valid,center[use],x[use],w)
            widths[ids[use[measured]],j] = True
    found = np.zeros((len(high),4),bool)
    found[ready] = True
    found[missing,1:3] = widths
    found[missing,3] = centered
    return found


def observe(folder,project,data,shared,phase,r,cfar,frames,cuts,n,area):
    cut = cuts["stacked"]
    before, fixed, support = {}, {k:{} for k in LENGTHS}, {}
    early = phase=="calibration"
    old = read(BASE/FILES[not early])
    for day,(graph,scores,masks) in frames.items():
        stacked = scores["stacked"]
        high = stacked[(stacked[:,0]>=cut)&~masks["either"]]
        values = supports(shared,r,project,data,day,high)
        rows = graph.mark(high)
        indexed = {m[3]:m[1] for m in rows}
        roles = np.array([indexed[graph.order[tuple(z[1:])]] for z in high])
        counters = lambda mask: dict(Counter(roles[mask].tolist()))
        assert counters(values[:,0])==old["support"][day]["measured_by_role"]
        no_edge = np.array([not refs and role in ("explicit_nonship","unmatched")
                            for refs,role in (graph.neighbors[graph.order[tuple(z[1:])]] for z in high)])
        before[day] = rows
        candidate = values[:,0].copy()
        for j,w in enumerate(LENGTHS):
            candidate |= values[:,j]
            fixed[w][day] = graph.mark(high[~(candidate&no_edge)])
        support[day] = dict(total=len(high), recovered_center=counters(values[:,3]&~values[:,0]),
                            measured64=counters(values[:,0]),
                            added_only32=counters(values[:,1]&~values[:,0]),
                            added_only16=counters(values[:,2]&~(values[:,0]|values[:,1])),
                            without_all_three=counters(~values[:,:3].any(1)))
        print(phase,day,support[day],flush=True)
    baseline = shared["score"](r,cfar,before,before,cut,n,area)
    assert baseline==old["baseline"]
    bounds = {w:shared["score"](r,cfar,m,before,cut,n,area) for w,m in fixed.items()}
    assert bounds[64]==old["ideal_remove_supported_charged_no_ship_edge"]
    payload = dict(support=support,baseline=baseline,cumulative_ideal_bounds=bounds,
                   protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                   upstream_sha256=digest(BASE/FILES[not early]), official_confirmation_scored=False)
    if not early:
        payload["lock_sha256"] = digest(folder/FILES[0])
    r.engine.save(folder/FILES[not early],payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--verify",action="store_true")
    a = p.parse_args()
    if any((HERE/name).exists()!=a.verify for name in FILES):
        raise FileExistsError("Check ordinary results")
    common = runpy.run_path(str(BASE/"study.py"))
    run = runpy.run_path(str(UPSTREAM/"study.py"))["run"]
    with TemporaryDirectory(prefix="west_pulse_downshift_",dir=a.data) as folder:
        f = Path(folder)
        run(a.project,a.data,f,observer=lambda *v:observe(f,a.project,a.data,common,*v))
        for name in FILES:
            if a.verify:
                assert (f/name).read_bytes()==(HERE/name).read_bytes()
            else:
                (f/name).replace(HERE/name)
        if a.verify:
            o = dict(byte_exact={n:digest(f/n) for n in FILES},official_confirmation_scored=False)
            (HERE/"verification.json").write_text(json.dumps(o,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
