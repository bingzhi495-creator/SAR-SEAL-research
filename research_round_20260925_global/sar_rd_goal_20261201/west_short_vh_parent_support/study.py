"""Recheck actual one-track pulse support with the parent SAFE sample mask."""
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
PREVIOUS = PUBLIC/"west_pulse_support_downshift"
SHARED = PUBLIC/"west_native_pulse_influence"
UPSTREAM = PUBLIC/"west_existing_gate_stack"
N = (64,32,16,8)
FILES = ("lock.json","results.json")


def parent_sample(geo,t,x):
    row,col = geo.focused(t,x)
    rr = np.rint(row).astype(int)+geo.burst_row-1
    cc = np.rint(col).astype(int)+geo.first_sample-1
    first,last = geo.first_valid,geo.last_valid
    line = np.clip(rr,0,len(first)-1)
    return (rr>=0)&(rr<len(first))&(first[line]>=0)&(cc>=first[line])&(cc<=last[line])


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def full(measured, mask, t, x, raw):
    active = np.flatnonzero(measured & mask.all(1))
    selected = raw[t[active],x[active,None]]
    halves = selected.reshape(len(active),2,t.shape[1]//2)
    good = np.isfinite(selected).all(1)&(abs(halves[:,:,1:-1])>0).any(2).all(1)
    result = np.zeros(len(t),dtype=bool)
    result[active[good]] = True
    return result


def support(common,r,project,data,day,high):
    reader = common["reader"]()
    xy,lon,lat,zone = reader["ground_positions"](r,project,data,day,high[:,1:].astype(int))
    src = reader["BASE"].source_dir(project,day)
    metrics = np.zeros((len(high),len(N),2),bool)
    for raw,geo,indices,_,center,x in reader["chip_centers"](r,src,day,xy,lon,lat,zone):
        for j,n in enumerate(N):
            t = center[:,None]+np.arange(-n//2,n//2)
            inside = (t[:,0]>=0)&(t[:,-1]<len(raw))&(x>=0)&(x<raw.shape[1])
            ii = np.flatnonzero(inside & ~metrics[indices,j].all(1))
            if not len(ii):
                continue
            puts = (geo.valid(t[ii],x[ii,None]),parent_sample(geo,t[ii],x[ii,None]))
            for k, keep in enumerate(puts):
                yes = full(~metrics[indices[ii],j,k],keep,t[ii],x[ii],raw)
                metrics[indices[ii[yes]],j,k] = True
    return metrics


def observer(folder,common,project,data,phase,r,cfar,frames,cutoffs,n,area):
    early = phase == "calibration"
    cut = cutoffs["stacked"]
    prior = read(PREVIOUS/FILES[not early])
    diagnostics, original, ideal = {}, {}, {k:{} for k in (64,32,16,8)}
    for day,(g,src,flags) in frames.items():
        a = src["stacked"]
        high = a[(a[:,0]>=cut)&~flags["either"]]
        measures = support(common,r,project,data,day,high)
        rows = g.mark(high)
        original[day] = rows
        rlabels = {m[3]:m[1] for m in rows}
        idx = [g.order[tuple(c[1:])] for c in high]
        role = np.asarray([rlabels[ix] for ix in idx])
        prior_masks, parent_masks = measures[:,:,0],measures[:,:,1]
        may_clear = np.asarray([not g.neighbors[ix][0] and g.neighbors[ix][1] in ("explicit_nonship","unmatched")
                               for ix in idx])
        known = prior["support"][day]
        old = {64:known["measured64"],32:known["added_only32"],16:known["added_only16"]}
        count = lambda mask: dict(Counter(role[mask].tolist()))
        strict = np.zeros(len(high),bool)
        with_parent = np.zeros(len(high),bool)
        progress = {}
        for j,w in enumerate(N):
            selected = prior_masks[:,j]
            if w>=16:
                assert count(selected&~strict)==old[w]
                strict |= selected
            newly = parent_masks[:,j]&~with_parent
            with_parent |= parent_masks[:,j]|selected if w>=16 else parent_masks[:,j]
            include = with_parent|strict
            ideal[w][day] = g.mark(high[~(include&may_clear)])
            progress[w] = dict(strict_cum=count(strict),parent_alone_this_width=count(parent_masks[:,j]),
                               new_parent_this_width=count(newly & ~strict),
                               parent_with_original_cum=count(include), weak_bounds=bool(w==8))
        assert count(~strict)==known["without_all_three"]
        diagnostics[day] = progress
        print(phase,day,{w:sum(v["parent_with_original_cum"].values()) for w,v in progress.items()},flush=True)
    score = common["score"]
    base = score(r,cfar,original,original,cut,n,area)
    assert base==prior["baseline"]
    output = dict(baseline=base,support=diagnostics,ideal_parent_and_original={
        k:score(r,cfar,m,original,cut,n,area) for k,m in ideal.items()},
        upstream_sha256=digest(PREVIOUS/FILES[not early]),protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
        official_confirmation_scored=False)
    if not early:
        output["lock_sha256"]=digest(folder/FILES[0])
    r.engine.save(folder/FILES[not early],output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    p = parser.parse_args()
    if any((HERE/k).exists()!=p.verify for k in FILES):
        raise FileExistsError("Check ordinary evidence")
    baseline = runpy.run_path(str(UPSTREAM/"study.py"))["run"]
    common = runpy.run_path(str(SHARED/"study.py"))
    with TemporaryDirectory(prefix="west_parent_pulse_",dir=p.data) as temp:
        f = Path(temp)
        baseline(p.project,p.data,f,observer=lambda *v:observer(f,common,p.project,p.data,*v))
        for k in FILES:
            source = f/k
            if p.verify:
                assert source.read_bytes()==(HERE/k).read_bytes()
            else:
                source.replace(HERE/k)
        if p.verify:
            (HERE/"verification.json").write_text(json.dumps(dict(byte_exact={k:digest(f/k) for k in FILES},
                  official_confirmation_scored=False),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
