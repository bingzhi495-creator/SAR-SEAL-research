"""Freeze a nonmonotonic native VH timing/contrast interaction before historical replay."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
DAYS = ("20200719", "20200724", "20200824", "20200910")
MOTIFS = ("linear", "brightness_square", "wrong_timing_interaction", "same_timing_interaction")
RATIO_FLOOR = 1e-24


def observations(samples, guard_api):
    z = np.asarray(samples, dtype=np.complex128)
    center, guard = z[...,7:10], z[..., guard_api.SIDES]
    center_power = (abs(center)**2).mean(axis=(1, 2))
    guard_power = (abs(guard)**2).mean(axis=(1, 2))
    ratio = 10*np.log10((center_power+RATIO_FLOOR)/(guard_power+RATIO_FLOOR))
    halves = guard.reshape(len(guard), 2, guard_api.WIDTH, len(guard_api.SIDES))
    def shifted(k):
        return guard_api.held_gain(np.roll(halves, k, axis=2).reshape(guard.shape), center)
    same, roll7, roll13 = guard_api.held_gain(guard, center), shifted(7), shifted(13)
    return np.column_stack((ratio, same-roll7, roll13-roll7))


def design(base, motif):
    _, b, sync, sham = base.T
    if motif == "linear":
        return base
    x = {"brightness_square": b*b,
         "wrong_timing_interaction": b*sham,
         "same_timing_interaction": b*sync}[motif]
    return np.column_stack((base, x))


def measure(guard, r, project, data, day, calls):
    return guard.measure(r, project, data, day, calls)


def fit(guard, r, project, data):
    features, target, audit = [], [], {}
    for day in DAYS[:2]:
        bank = r.engine.open_bank(data, project, day, "train")
        cal = r.engine.original(data, day, "full")
        base_sites = set(map(tuple, bank.calls[:, 1:]))
        assert not base_sites.intersection(map(tuple, cal[:, 1:]))
        i, roles, _ = r.engine.labelled(data, project, day, bank.calls)
        known = roles > 0
        calls, known_role = bank.calls[i[known]], roles[known]
        v = measure(guard, r, project, data, day, calls)
        finite = np.isfinite(v).all(axis=1)
        x = np.column_stack((calls[finite, 0], v[finite]))
        nonship = known_role[finite] == 1
        assert np.all(np.isin(known_role[finite], (1, 2)))
        features.append(x)
        target.append(nonship)
        audit[day] = {"fit_ships":int((~nonship).sum()), "fit_explicit_nonships":int(nonship.sum()),
                      "fit_unique_sites":len(set(map(tuple,calls[finite,1:]))),
                      "known_without_support":int((~finite).sum()),
                      "fit_center_calibration_overlap":0}
    x,y = np.vstack(features), np.concatenate(target)
    scale = StandardScaler().fit(x)
    norm = np.clip(scale.transform(x), -4, 4)
    arms = {}
    for motif in MOTIFS:
        feat = design(norm, motif)
        transform = StandardScaler().fit(feat)
        model = LogisticRegression(C=1., class_weight="balanced", max_iter=300, tol=1e-8)
        model.fit(transform.transform(feat), y)
        assert model.n_iter_[0] < model.max_iter
        arms[motif] = transform, model
    audit["solver"] = {motif: {"iterations":int(model.n_iter_[0]),
                               "parameters":int(model.coef_.size+model.intercept_.size)}
                       for motif, (_, model) in arms.items()}
    return scale, arms, audit


def frame(guard, r, cfar, project, data, day, scale, arms):
    original = r.engine.original(data, day, "full")
    high = original[original[:,0] >= r.CUT]
    v = measure(guard, r, project, data, day, high)
    finite = np.isfinite(v).all(axis=1)
    values = np.full((len(high), len(arms)), np.nan)
    if finite.any():
        base = np.clip(scale.transform(np.column_stack((high[finite,0],v[finite]))),-4,4)
        for col, (motif, (transform, model)) in enumerate(arms.items()):
            values[finite,col] = model.decision_function(transform.transform(design(base,motif)))
    graph,_,_ = cfar.attach(r,data,project,day,"full",(original,high,None),day in DAYS[:2])
    print(day, len(high), int(finite.sum()), flush=True)
    return graph,high,values


def marked(frames, index, cut):
    out = {}
    for d,(graph, high, values) in frames.items():
        if cut is None:
            row = high
        else:
            scores = values[:,index]
            row = high[(~np.isfinite(scores)) | (scores<cut)]
        out[d] = graph.mark(row)
    return out


def ships(marked_rows):
    return {day:{ship for _,role,ship,_ in items if role=="tp"}
            for day,items in marked_rows.items()}


def score(r, marks, n, area):
    return r.engine.earlier_score.snapshot(r.engine.rank_inputs(marks),r.CUT,n,area)


def calibrate(r, f, n, area):
    baseline_mark = marked(f, 0, None)
    required = ships(baseline_mark)
    base = score(r, baseline_mark,n,area)
    assert [len(required[d]) for d in DAYS[:2]] == [22,49]
    locks = {}
    for j,arm in enumerate(MOTIFS):
        v = np.concatenate([frame[2][:,j] for frame in f.values()])
        candidates = np.unique(v[np.isfinite(v)])
        best = (base["breakdown"]["explicit_nonship"],base["fp"],0)
        gate, locked = None,base
        qualifying = 0
        for q in candidates:
            marks = marked(f,j,float(q))
            got = ships(marks)
            if not all(required[d] <= got[d] for d in f):
                continue
            qualifying += 1
            summary = score(r,marks,n,area)
            n_removed = sum(len(baseline_mark[d])-len(marks[d]) for d in f)
            test = (summary["breakdown"]["explicit_nonship"],summary["fp"],n_removed)
            if test < best:
                best,gate,locked = test,float(q),summary
        locks[arm] = {"cut":gate,"safe_nonempty_thresholds":qualifying,
                      "total_unique_observable_thresholds":len(candidates),
                      "point":locked,"exact_july_ship_identity_retention":True}
    return base,locks


def replay(r, f, locks, n, area):
    base_mark = marked(f,0,None)
    base_ships = ships(base_mark)
    groups = {"original":score(r,base_mark,n,area)}
    for j,(arm,gate) in enumerate(locks.items()):
        out = marked(f,j,gate["cut"])
        ids = ships(out)
        point = score(r,out,n,area)
        point["identity_change"] = {
            d:{"baseline_ship_id_lost": len(base_ships[d]-ids[d]),
               "new_ship_id":len(ids[d]-base_ships[d]),
               "removed_from_raw_high":len(base_mark[d])-len(out[d])}
            for d in f
        }
        groups[arm]=point
    support = {
        d:{"raw_high":len(calls),
           "complete":int(np.isfinite(v[:,0]).sum()),
           "known_by_fixed_baseline": {
               label:{"total":int(sum(role==label for _,role,_,_ in base_mark[d])),
                      "complete":int(sum(role==label and ready[i] for _,role,_,i in base_mark[d]))}
               for label in ("tp","explicit_nonship","unmatched","duplicate","ignored")
           }}
        for d,(graph,calls,v) in f.items()
        for ready in ({graph.order[tuple(row[1:])]:bool(ok)
                       for row,ok in zip(calls,np.isfinite(v[:,0]),strict=True)},)
    }
    return {"workpoints":groups,"coverage":support}


def run(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project/s) for s in ("tools_local","power_rd_projection","local_rd_input","")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC/"rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC/"west_joshi_rd_cfar_baseline/cfar.py")))
    sys.path.insert(0,str(PUBLIC/"west_short_vh_guard_iq_prediction"))
    import guard_iq as guard

    def new_estimates(x):
        return observations(x,guard)
    guard.estimates = new_estimates
    test_guard = np.random.default_rng(315).normal(size=(3,64,17))
    assert np.isfinite(new_estimates(test_guard)).all()
    base = np.array([[1.,2.,3.,4.],[-1.,2.,-3.,4.]])
    assert design(base,"same_timing_interaction")[:,-1].tolist()==[6.,-6.]
    assert design(base,"wrong_timing_interaction")[:,-1].tolist()==[8.,8.]
    scale, arms, fit_audit = fit(guard,r,project,data)
    early = {d:frame(guard,r,cfar,project,data,d,scale,arms) for d in DAYS[:2]}
    n,area = r.engine.EXPECTED_TRAIN_AND_LOCK
    base, gates = calibrate(r,early,n,area)
    lock = {
        "protocol_sha256":sha256((HERE/"PROTOCOL_ZH.md").read_bytes()).hexdigest(),
        "training":fit_audit,"original":base,"locks":gates,
        "late_read_before_lock":False,"formal_confirmation_scored":False,
    }
    r.engine.save(output/"lock.json",lock)
    print("July locked", {arm:x["cut"] for arm,x in gates.items()},flush=True)
    late = {d:frame(guard,r,cfar,project,data,d,scale,arms) for d in DAYS[2:]}
    area,n = r.engine.SCOPES["full"]
    out = replay(r,late,gates,n,area)
    assert (out["workpoints"]["original"]["tp"],out["workpoints"]["original"]["fp"])==(136,631)
    out.update(lock_sha256=sha256((output/"lock.json").read_bytes()).hexdigest(),
               formal_confirmation_scored=False)
    r.engine.save(output/"results.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("data",type=Path)
    p.add_argument("--output",type=Path,default=HERE)
    a=p.parse_args()
    assert not a.output.joinpath("lock.json").exists()
    run(a.project,a.data,a.output)

