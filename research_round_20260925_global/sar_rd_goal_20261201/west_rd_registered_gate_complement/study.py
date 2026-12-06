"""Test frozen vote combinations on five measured native RD gates."""
import argparse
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
FILES = ("lock.json", "results.json")
RIDGE = "west_rd_half_local_ridge_gate"
SUBSPACE = "west_rd_crossfit_spectral_subspace"
TRACK = "west_rd_quarter_spectral_trajectory"
GATES = (("pooled", RIDGE, "pooled_frequency", 2),
         ("seven_band", SUBSPACE, "no_projection", 0),
         ("rotated", SUBSPACE, "rotated_subspace", 2),
         ("fixed_bin", TRACK, "fixed_bin_crossfit", 0),
         ("linear", TRACK, "linear_crossfit", 1))
POINTS = range(1,len(GATES)+2)


def load(path):
    return SimpleNamespace(**runpy.run_path(str(PUBLIC/path)))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def positions(frames, thresholds):
    result = {}
    for day, (graph, high, signal, classic) in frames.items():
        support = np.isfinite(signal).all(1)
        fail = support[:,None] & (signal[:, :len(GATES)] < thresholds)
        result[day] = (graph,high,fail)
    return result


def rank(r, frames, pick, n, area):
    marks = {day: graph.mark(high[pick[day]]) for day,(graph,high,_) in frames.items()}
    value = r.engine.earlier_score.snapshot(r.engine.rank_inputs(marks),r.CUT,n,area)
    ids = {day:{q[2] for q in rows if q[1]=="tp"} for day, rows in marks.items()}
    return value,ids


def votes(r, frames, n, area, base):
    results = {}
    for k in POINTS:
        use = {d:fail.sum(1)<k for d,(_,_,fail) in frames.items()}
        value,ids = rank(r,frames,use,n,area)
        delta = {d:{"lost":len(base[d]-q),"gained":len(q-base[d])} for d,q in ids.items()}
        results[k] = dict(point=value,ship_identity_change=delta)
    return results


def verify_separate(r, frames, n, area, *, early):
    for i,(name,folder,arm,_) in enumerate(GATES):
        values,_ = rank(r,frames,{k:~fail[:,i] for k,(_,_,fail) in frames.items()},n,area)
        if early:
            reference = read(PUBLIC/folder/"lock.json")["choices"][arm]["identities"]["point"]
        elif folder==TRACK:
            reference = read(PUBLIC/folder/"results.json")["frozen"][arm]["identities"][0]
        elif folder==SUBSPACE:
            reference = read(PUBLIC/folder/"results.json")["frozen"][arm]["identities"][0]
        else:
            reference = read(PUBLIC/folder/"results.json")["replay"][arm]["frozen"]["identities"][0]
        if values != reference:
            raise ValueError(f"The individual {name} gate did not reproduce its original lock or replay")


def profile(frames):
    occurrence = {}
    oracle = {}
    for day,(graph, high, fail) in frames.items():
        count = fail.sum(1)
        roles = [graph.neighbors[graph.order[(int(y),int(x))]] for _,y,x in high]
        veto = np.asarray([len(aa)==0 and role in ("explicit_nonship","unmatched")
                           for aa,role in roles]) & (count > 0)
        oracle[day] = ~veto
        assigned = sorted(graph.mark(high),key=lambda v:v[3])
        if len(assigned)!=len(high) or not np.array_equal([v[0] for v in assigned],high[:,0]):
            raise ValueError("Original role lookup was misaligned")
        by_role = {}
        for role in sorted({v[1] for v in assigned}):
            use = np.asarray([v[1]==role for v in assigned])
            matrix = fail[use].astype(int)
            by_role[role] = dict(votes=np.bincount(count[use],minlength=len(GATES)+1).tolist(),
                                 gate_intersection=(matrix.T@matrix).tolist())
        occurrence[day] = by_role
    return occurrence, oracle


def run(project,data,folder):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/n) for n in ("tools_local","power_rd_projection","local_rd_input","")]
    ridge,sub,track = (load(f"{n}/study.py") for n in (RIDGE,SUBSPACE,TRACK))
    r = load("rd_native_spectral_filter/rd_filter.py")
    cfar = load("west_joshi_rd_cfar_baseline/cfar.py")
    threshold = np.array([read(PUBLIC/folder_/"lock.json")["choices"][arm]["identities"]["gate"]
                          for _,folder_,arm,_ in GATES])
    original = ridge.half_contrast
    def readout(cfar,traces):
        z = original(cfar,traces)
        s = sub.physical_readout(cfar,traces)
        t = track.physical_readout(cfar,traces)
        return np.column_stack((z[:,2],s[:,0],s[:,2],t[:,0],t[:,1],z[:,3]))
    with patch.dict(ridge.measure.__globals__,{"half_contrast":readout,
                          "ARMS":tuple(a[0] for a in GATES)}):
        data_early, early_support = ridge.observations(r,cfar,data,project,r.wind["EARLY"])
        n,area = r.engine.EXPECTED_TRAIN_AND_LOCK
        early = positions(data_early,threshold)
        verify_separate(r,early,n,area,early=True)
        base,ids = rank(r,early,{d:np.ones(len(h),bool) for d,(_,h,_) in early.items()},n,area)
        assert (base["tp"],base["fp"])==(71,316)
        vote = votes(r,early,n,area,ids)
        okay = [k for k,v in vote.items() if not any(q["lost"] for q in v["ship_identity_change"].values())]
        selected = min(okay,key=lambda k:(vote[k]["point"]["fp"],-k))
        lock = folder/"lock.json"
        r.engine.save(lock,dict(votes=vote,selected=selected,gate_thresholds=dict(zip((g[0] for g in GATES),threshold)),
            source_locks={d:digest(PUBLIC/d/"lock.json") for d in (RIDGE,SUBSPACE,TRACK)},
            support=early_support,protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),late_data_used_to_lock=False))
        print("Joint July vote locked",selected,flush=True)
        data_late,support = ridge.observations(r,cfar,data,project,r.wind["LATE"])
    n, area = r.engine.SCOPES["full"][1],r.engine.SCOPES["full"][0]
    late = positions(data_late,threshold)
    verify_separate(r,late,n,area,early=False)
    old,ids = rank(r,late,{d:np.ones(len(h),bool) for d,(_,h,_) in late.items()},n,area)
    assert (old["tp"],old["fp"])==(136,631)
    whole = votes(r,late,n,area,ids)
    occurrence, oracle = profile(late)
    advantage, present = rank(r,late,oracle,n,area)
    assert present==ids
    r.engine.save(folder/"results.json",dict(original=old,votes=whole,
             masks_and_overlap=occurrence,ideal_only_drop_accounted_alerts_in_any_gate=advantage,
             selected=selected,lock_sha256=digest(lock),support=support,
             formal_confirmation_scored=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if any((HERE/name).exists()!=args.verify for name in FILES):
        raise FileExistsError("Check existing evaluation receipts")
    with TemporaryDirectory(prefix="west_gate_votes_",dir=args.data) as tmp:
        dest = Path(tmp)
        run(args.project,args.data,dest)
        if args.verify:
            verify = {}
            for name in FILES:
                if (dest/name).read_bytes()!=(HERE/name).read_bytes():
                    raise ValueError(f"Independent gate replay changed {name}")
                verify[name]=digest(dest/name)
            (HERE/"verification.json").write_text(json.dumps(
                dict(byte_exact=verify,formal_confirmation_scored=False),indent=2)+"\n",encoding="utf8")
        else:
            for name in FILES:
                (dest/name).replace(HERE/name)


if __name__=="__main__":
    main()
