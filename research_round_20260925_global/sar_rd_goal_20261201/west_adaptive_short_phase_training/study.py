"""Fit equal-budget native RD scores using genuine 8-pulse blocks per acquisition."""
from argparse import ArgumentParser, SUPPRESS
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.stats import rankdata


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EARLY = ROOT / "west_early_shared_guard"
AFFINITY = ROOT / "west_split_spectrum_affinity"
COHORT = ROOT / "west_early_spectrum_transfer" / "study.py"
LENGTHS = (64, 32, 16, 8)
ARMS = ("power", "phase", "shift", "amplitude")
MODES = ("only64", "adaptive")
FILES = ("lock.json", "results.json")
NAMES = ("power_db", "peak_concentration", "phase", "shift", "amplitude")
COLUMNS = np.arange(-2, 3)
WEIGHTS = np.hanning(8)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def adjacent_disparity(block):
    left, right = block[..., :-1], block[..., 1:]
    product = (left.conj() * right).sum(axis=2)
    denominator = (np.abs(left)**2).sum(axis=2) * (np.abs(right)**2).sum(axis=2)
    equal = np.divide(np.abs(product)**2, denominator, out=np.zeros_like(denominator),
                      where=denominator > 0)
    return equal[..., 1:3].mean(axis=2) - equal[..., (0, 3)].mean(axis=2)


def measured_features(samples):
    z = np.asarray(samples, dtype=np.complex128)
    if z.ndim != 3 or z.shape[1] not in LENGTHS or z.shape[2] != 5 or not np.isfinite(z).all():
        raise ValueError("Expected complete finite windows of measured complex pulses")
    block = z.reshape(len(z), -1, 8, 5)
    energy = (np.abs(block)**2).sum(axis=2)
    active = (energy[..., 2] > 0) & (energy[..., 0] > 0) & (energy[..., 4] > 0)
    centered = energy[..., 1:4].mean(axis=2)
    outer = energy[..., (0, 4)].mean(axis=2)
    spectral = np.abs(np.fft.fft(block[..., 2]*WEIGHTS, axis=2))**2
    total = spectral.sum(axis=2)
    active &= total > 0
    keep = active.all(axis=1) & (np.abs(z[..., 2]).reshape(len(z), 2, -1)[:, :, 1:-1]>0).any(2).all(1)
    feature = np.full((len(z), len(NAMES)), np.nan)
    feature[keep, 0] = (10*np.log10(centered[keep]/outer[keep])).mean(axis=1)
    feature[keep, 1] = (spectral[keep].max(axis=2)/total[keep]).mean(axis=1)
    shifted = block.copy()
    shifted[..., 1::2] = np.roll(block[..., 1::2], 3, axis=2)
    feature[keep, 2:] = np.column_stack([
        np.median(adjacent_disparity(x[keep]), axis=1) for x in (block, shifted, np.abs(block))
    ])
    return feature


def sample(guard, parent, context, source, day, xy, lon, lat, zone, expected_product=None):
    score = np.full((len(xy), len(LENGTHS), len(NAMES)), np.nan)
    margin_best = np.full((len(xy), len(LENGTHS)), -np.inf)
    preference = np.full((len(xy), len(LENGTHS)), 10)
    for raw, geo, ids, rows, center, col in guard.chip_centers(
            context, source, day, xy, lon, lat, zone, expected_product=expected_product):
        x = col[:, None] + COLUMNS
        for j, width in enumerate(LENGTHS):
            for order, shift in enumerate((0,-1,1) if width == 8 else (0,)):
                t = center[:, None] + shift + np.arange(-width//2,width//2)
                margin = np.minimum.reduce((rows, 511-rows, t[:, 0], len(raw)-1-t[:,-1],
                                            x[:,0], raw.shape[1]-1-x[:,-1]))
                better = (order < preference[ids,j]) | (
                    (order == preference[ids,j]) & (margin > margin_best[ids,j]))
                eligible = np.flatnonzero((margin >= 0) & better)
                for start in range(0,len(eligible),32):
                    i = eligible[start:start+32]
                    tt, xx = t[i,:,None], x[i,None,:]
                    safe = parent(geo,tt,xx).all((1,2))
                    if width > 8:
                        safe |= geo.valid(tt,xx).all((1,2))
                    i = i[safe]
                    if not len(i):
                        continue
                    blocks = raw[t[i,:,None],x[i,None,:]]
                    complete = np.isfinite(blocks).all((1,2))
                    i = i[complete]
                    if not len(i):
                        continue
                    readings = measured_features(blocks[complete])
                    ok = np.isfinite(readings).all(axis=1)
                    selected = i[ok]
                    score[ids[selected],j] = readings[ok]
                    margin_best[ids[selected],j] = margin[selected]
                    preference[ids[selected],j] = order
    assert np.array_equal(np.isfinite(score).all(axis=2), np.isfinite(margin_best))
    return score, preference


def choose_wave(measured):
    support = np.isfinite(measured).all(axis=2)
    row = np.arange(len(measured))
    return measured[row,support.argmax(axis=1)], np.where(support.any(axis=1),
                                                        np.asarray(LENGTHS)[support.argmax(axis=1)], 0)


def design(features, arm):
    control = np.zeros(len(features)) if arm == "power" else features[:, NAMES.index(arm)]
    return np.column_stack((features[:,:2], control))


def load_guard():
    sys.path.insert(0,str(ROOT/"west_short_vh_guard_iq_prediction"))
    import guard_iq
    return guard_iq


def fit_admission(project, data, path, parent):
    guard = load_guard()
    admit = runpy.run_path(str(EARLY/"guard_admission.py"))["admit"]

    def at(r, source_dir, day, xy, lon, lat, zone, *, expected_product):
        return choose_wave(sample(guard,parent,r,source_dir,day,xy,lon,lat,zone,expected_product)[0])[0]

    with patch.object(guard,"measure_at",at):
        report, values = admit(project,data)
    notes = {"dates":report["dates"], "audit":report["combined"], "features":NAMES,
             "separate_from_july_calibration":True}
    np.savez(path, report=json.dumps(notes), **values)


def fit(sub, project, data, output):
    temp = output/"training.npz"
    invocation = [sys.executable,"-B",str(Path(__file__)),str(project),str(data),"--materialize-training",str(temp)]
    subprocess.run(invocation,check=True)
    with np.load(temp,allow_pickle=False) as source:
        x,y,group = (source[k] for k in ("features","labels","days"))
        prior = json.loads(str(source["report"]))
    temp.unlink()
    valid = np.isfinite(x).all(axis=1)
    x,y,group = x[valid],y[valid],group[valid]
    with patch.dict(sub.fit_models.__globals__, {"ARMS":ARMS, "design":design}):
        models, counts = sub.fit_models(x,y)
    actual = dict(source=prior,samples=len(y),by_role={"ship":int(y.sum()),"explicit_nonship":int((~y).sum())},
                  exposure=counts, source_acquisitions=int(len(np.unique(group))),
                  processed_slots={k:v*sub.BATCH for k,v in counts.items()}, seeds=sub.SEEDS,
                  parameters_per_head=4, optimizer="AdamW and independent cosine schedule")
    return models,actual


def report_support(shared, graph, calls, grades, widths, preference):
    classes = shared.role_array(graph,calls)
    measures = {}
    for w in (*LENGTHS, 0):
        use = widths==w
        known = use & np.isin(classes,("tp","explicit_nonship"))
        roles = dict(Counter(classes[use]))
        y = classes[known]=="tp"
        row = {"roles":roles, "observations":int(use.sum())}
        if w:
            row["known_AUC"]={name: shared_auc(grades[known,k],y) for k,name in enumerate(NAMES)}
        if w == 8:
            row["signed_offset"]={str(offset):int((use & (preference[:,-1]==rank)).sum())
                                  for rank,offset in enumerate((0,-1,1))}
        measures[w] = row
    return measures


def shared_auc(scores, labels):
    count = int(labels.sum())
    others = len(labels)-count
    if count==0 or others==0:
        return None
    return float((rankdata(scores)[labels].sum() - count*(count+1)/2)/(count*others))


def run(project, data, output):
    sub = SimpleNamespace(**runpy.run_path(str(COHORT)))
    model, training = fit(sub,project,data,output)
    guard = load_guard()
    parent = runpy.run_path(str(ROOT/"west_short_vh_parent_support"/"study.py"))["parent_sample"]
    shared = SimpleNamespace(**runpy.run_path(str(ROOT/"west_stationary_center_coherence"/"study.py")))
    held = shared.load("west_held_multitaper_line/study.py")
    affinity = shared.load("west_split_spectrum_affinity/study.py")
    setup = shared.load("west_native_pulse_influence/study.py")
    stack = shared.load("west_existing_gate_stack/study.py")
    engine_score = setup.score

    def observer(phase, rank, cfar, frames, cuts, n, area):
        early = phase=="calibration"
        name = FILES[not early]
        cut = cuts["stacked"]
        source = read(AFFINITY/name)
        lists, old, inherited = shared.current_candidates(rank,frames,cut,project,data,source,held,affinity,setup)
        before = {day:graph.mark(high) for day,(graph,high,_) in lists.items()}
        original = {day:graph.mark(calls) for day,(graph,_,calls) in lists.items()}
        known = {d:shared.identities(v) for d,v in before.items()}
        assert held.snapshot(rank.engine,before,cut,n,area,known)["point"]==old
        assert held.snapshot(rank.engine,original,cut,n,area,known)==inherited
        support = {}
        fitted_data = {}
        for day,(graph,_,calls) in lists.items():
            xy,lon,lat,zone = guard.ground_positions(rank,project,data,day,calls[:,1:].astype(int))
            src = guard.BASE.source_dir(project,day)
            grade, pref = sample(guard,parent,rank,src,day,xy,lon,lat,zone)
            used,widths = choose_wave(grade)
            support[day] = report_support(shared,graph,calls,used,widths,pref)
            fitted_data[day] = (graph,calls,{"only64":grade[:,0],"adaptive":used})
            print(phase,day,{w:item["observations"] for w,item in support[day].items()},flush=True)

        def score(marks):
            return engine_score(rank,cfar,marks,original,cut,n,area)

        baseline = score(original)
        assert baseline["point"]==inherited["point"]
        options = {}
        for mode in MODES:
            for label, trained in model.items():
                with patch.dict(sub.predict.__globals__,{"design":design}):
                    predictions = {d:sub.predict(value[mode],trained) for d,(_,_,value) in fitted_data.items()}
                options[f"{mode}/{label}"] = {
                    str(value):score({d:g.mark(c[~(predictions[d]<value)]) for d,(g,c,_) in fitted_data.items()})
                    for value in sub.CUTS
                }
        if early:
            selected = {}
            for arm,trials in options.items():
                valid = [(case["point"]["breakdown"].get("explicit_nonship",0),case["point"]["fp"],float(k),k)
                         for k,case in trials.items() if not any(case["lost"].values())
                         and case["point"]["fp"] < baseline["point"]["fp"]
                         and case["point"]["breakdown"].get("explicit_nonship",0) <
                         baseline["point"]["breakdown"]["explicit_nonship"]]
                selected[arm] = min(valid)[-1] if valid else None
            chronology = {"training":training,"late_read_before_lock":False}
        else:
            lock = output/FILES[0]
            selected = read(lock)["selected"]
            chronology = {"lock_sha256":digest(lock)}
        effective = {k:options[k][v] if v is not None else baseline for k,v in selected.items()}
        results = dict(frozen=baseline, complete_windows=support, fixed_trials=options, selected=selected,
                       frozen_outcomes=effective, formal_confirmation_scored=False,
                       protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"), inherited_digest=digest(AFFINITY/name),
                       **chronology)
        rank.engine.save(output/name,results)
        print(phase,selected,{k:(r["point"]["tp"],r["point"]["fp"]) for k,r in effective.items()},flush=True)

    with TemporaryDirectory(prefix="west_short_phase_ancestor_",dir=data) as scratch:
        folder=Path(scratch)
        stack.run(project,data,folder,observer=observer)
        assert all((folder/f).read_bytes()==(shared.STACK/f).read_bytes() for f in FILES)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--materialize-training",type=Path,help=SUPPRESS)
    args=parser.parse_args()
    if args.materialize_training:
        p = args.materialize_training.resolve()
        if (p.exists() or p.name!="training.npz" or not p.parent.name.startswith("west_short_phase_fit_")
                or p.parent.parent!=args.data.resolve()):
            parser.error("Training path must belong to this ordinary temporary run")
        parent=runpy.run_path(str(ROOT/"west_short_vh_parent_support"/"study.py"))["parent_sample"]
        fit_admission(args.project,args.data,p,parent)
        return
    if any((HERE/f).exists()!=args.verify for f in FILES):
        parser.error("Check expected first-run or existing verification receipts")
    with TemporaryDirectory(prefix="west_short_phase_fit_",dir=args.data) as tmp:
        out=Path(tmp)
        run(args.project,args.data,out)
        for f in FILES:
            if args.verify:
                if (out/f).read_bytes()!=(HERE/f).read_bytes():
                    raise ValueError(f"Independent short-pulse replay differs: {f}")
            else:
                (out/f).replace(HERE/f)
    if args.verify:
        value=dict(byte_exact={f:digest(HERE/f) for f in FILES},formal_confirmation_scored=False)
        (HERE/"verification.json").write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
