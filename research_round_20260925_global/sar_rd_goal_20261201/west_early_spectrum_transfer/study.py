"""Train matched short-window scores on early acquisitions and replay a fixed work point."""
from argparse import ArgumentParser, SUPPRESS
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
AFFINITY = PARENT / "west_split_spectrum_affinity"
EARLY = PARENT / "west_early_shared_guard"
ARMS = ("power", "aligned", "shifted")
ROUNDS = (300, 500)
CUTS = (.05, .10, .15, .25, .35, .45)
SEEDS = (11, 29, 47)
BATCH = 24
FILES = ("lock.json", "results.json")
SIDES = np.r_[0:5, 12:17]
CORE = slice(7, 10)
HANN = np.hanning(32)


def measured_features(samples):
    values = np.asarray(samples, dtype=np.complex128)
    if values.ndim != 3 or values.shape[1:] != (64, 17):
        raise ValueError("Expected measured 64 by 17 array windows")
    halves = values.reshape(-1, 2, 32, 17)
    power = abs(np.fft.fft(halves * HANN[None, None, :, None], n=128, axis=2))**2
    center = power[..., CORE].mean(axis=3)
    side = power[..., SIDES].mean(axis=3)
    cx = center.sum(axis=2, keepdims=True)
    sx = side.sum(axis=2, keepdims=True)
    valid = ((cx > 0) & (sx > 0)).all(axis=(1, 2))
    uc = np.sqrt(center[valid] / cx[valid])
    us = np.sqrt(side[valid] / sx[valid])

    def similarity(shift):
        held_center = np.roll(uc[:, 1], shift, axis=1)
        held_side = np.roll(us[:, 1], shift, axis=1)
        return (uc[:, 0]*held_center - (uc[:, 0]*held_side + us[:, 0]*held_center)/2).sum(axis=1)

    total_center = (abs(values[valid, :, CORE])**2).mean(axis=(1, 2))
    total_side = (abs(values[valid][..., SIDES])**2).mean(axis=(1, 2))
    out = np.full((len(values), 3), np.nan)
    out[valid] = np.column_stack((10*np.log10(total_center/total_side), similarity(0),
                                  (similarity(-32) + similarity(32))/2))
    return out


def design(x, name):
    return np.column_stack((x[:, 0], np.zeros(len(x)) if name == "power" else x[:, ARMS.index(name)]))


def paired_batch(labels, seed, steps):
    rng = np.random.default_rng(seed + 190431)
    halves = [rng.choice(np.flatnonzero(labels == state), size=(steps, BATCH//2))
              for state in (False, True)]
    return np.column_stack(halves)


def train(x, y, steps, batch, seed):
    rng = np.random.default_rng(seed)
    weight = rng.normal(0, .05, size=x.shape[1])
    first, second = np.zeros_like(weight), np.zeros_like(weight)
    for index, subset in enumerate(batch[:steps], start=1):
        sample = x[subset]
        error = expit(sample @ weight) - y[subset]
        grad = sample.T @ error / len(subset)
        first = .9*first + .1*grad
        second = .999*second + .001*grad**2
        lr = .00002 + (.002-.00002)*(1+np.cos(np.pi*(index-1)/(steps-1)))/2
        estimate = first/(1-.9**index)
        rms = np.sqrt(second/(1-.999**index)) + 1e-8
        decayed = weight.copy()
        decayed[-1] = 0.
        weight -= lr * (estimate/rms + .01*decayed)
    return weight


def fit_models(x, y):
    steps = {n:ceil(n*len(y)/BATCH) for n in ROUNDS}
    models = {}
    for seed in SEEDS:
        batch = paired_batch(y, seed, steps[500])
        for name in ARMS:
            values = design(x, name)
            mean = values.mean(axis=0)
            scale = np.maximum(values.std(axis=0), 1e-4)
            values = np.column_stack(((values-mean)/scale, np.ones(len(values))))
            for n in ROUNDS:
                weight = train(values, y.astype(float), steps[n], batch, seed)
                models.setdefault(f"{name}/{n}", []).append((name, mean, scale, weight))
    return models, steps


def predict(x, models):
    name, _, _, _ = models[0]
    score = np.full(len(x), np.nan)
    ok = np.isfinite(x).all(axis=1)
    values = design(x[ok], name)
    preds = [expit(np.column_stack(((values-mean)/scale, np.ones(len(values)))) @ weight)
             for _, mean, scale, weight in models]
    score[ok] = np.mean(preds, axis=0)
    return score


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def materialize_training(project, data, path):
    aux = runpy.run_path(str(EARLY / "guard_admission.py"))
    sys.path.insert(0, str(PARENT / "west_short_vh_guard_iq_prediction"))
    import guard_iq
    with patch.object(guard_iq, "estimates", measured_features):
        receipt, values = aux["admit"](project, data)
    np.savez(path, report=json.dumps(receipt), **values)


def run(project, data, output):
    scratch = output / "training.npz"
    subprocess.run([sys.executable, "-B", str(HERE / "study.py"), str(project), str(data),
                    "--materialize-training", str(scratch)], check=True)
    with np.load(scratch, allow_pickle=False) as cohort:
        features, labels, day_names = (cohort[k] for k in ("features", "labels", "days"))
        early_receipt = json.loads(str(cohort["report"]))
    scratch.unlink()
    sys.path.insert(0, str(PARENT / "west_short_vh_guard_iq_prediction"))
    import guard_iq
    valid = np.isfinite(features).all(axis=1)
    features, labels, day_names = features[valid], labels[valid], day_names[valid]
    folds = {}
    for day in np.unique(day_names):
        lp = day_names == day
        models, steps = fit_models(features[~lp], labels[~lp])
        folds[str(day)] = dict(fit=int((~lp).sum()), hold=int(lp.sum()), actual_updates=steps,
                               auc={k:roc_auc_score(labels[lp],predict(features[lp], v))
                                    for k,v in models.items()})
    models, steps = fit_models(features, labels)
    print("Learned early controls", len(features), steps, flush=True)
    affinity = runpy.run_path(str(AFFINITY / "study.py"))
    span = runpy.run_path(str(PARENT / "west_held_multitaper_line" / "study.py"))
    parent = runpy.run_path(str(span["PARENT"] / "study.py"))
    compact = runpy.run_path(str(span["COMPACT"] / "study.py"))
    common = runpy.run_path(str(span["COMMON"] / "study.py"))
    reader = common["reader"]()
    upstream = runpy.run_path(str(span["UPSTREAM"] / "study.py"))

    def observer(phase, r, cfar, frames, cutoffs, number, area):
        first = phase == "calibration"
        filename = FILES[not first]
        parent_receipt = read(AFFINITY / filename)
        cut = cutoffs["stacked"]
        rows, old, support = {}, {}, {}
        for day, (graph, scores, masks) in frames.items():
            candidates = scores["stacked"]
            calls = candidates[(candidates[:, 0] >= cut) & ~masks["either"]]
            # Use the previously locked -0.20 spectrum arm.
            with patch.dict(span["run"].__globals__, {"line_views": affinity["spectral_views"],
                                                        "ARMS": affinity["ARMS"]}):
                fixed, _, _ = span["measure"](parent, compact, reader, r, project, data, day, calls)
            known = calls[~(fixed[:, 0] < -.20)]
            native = SimpleNamespace(native=r.native)
            with patch.object(guard_iq, "estimates", measured_features):
                vals = guard_iq.measure(native, project, data, day, known)
            old[day] = graph.mark(known)
            live = np.isfinite(vals).all(axis=1)
            by_id = {q[3]: q[1] for q in old[day]}
            labels_in_domain = np.asarray([by_id[graph.order[tuple(row[1:])]] for row in known])
            rows[day] = graph, known, vals, live
            support[day] = dict(total=len(known), supported=int(live.sum()),
                                roles=dict(Counter(labels_in_domain[live].tolist())))
            print(phase, day, len(known), int(live.sum()), flush=True)
        old_ids = {d:{m[2] for m in v if m[1] == "tp"} for d,v in old.items()}
        base = span["snapshot"](r.engine, old, cut, number, area, old_ids)
        if base["point"] != parent_receipt["effective"]["aligned"]["point"]:
            raise ValueError("Inherited spectrum operating point diverged")

        def score(marks):
            return span["snapshot"](r.engine, marks, cut, number, area, old_ids)

        opts = {}
        for name, model in models.items():
            prediction = {d:predict(arr, model) for d, (_, _, arr, _) in rows.items()}
            opts[name] = {}
            for limit in CUTS:
                points = {d:graph.mark(calls[~(prediction[d]<limit)])
                          for d,(graph,calls,_,_) in rows.items()}
                opts[name][str(limit)] = score(points)
        if first:
            selections = {}
            for name, options in opts.items():
                choices = [limit for limit,row in options.items()
                           if row["point"]["fp"] < base["point"]["fp"]
                           and row["point"]["breakdown"].get("explicit_nonship",0) <
                               base["point"]["breakdown"].get("explicit_nonship",0)
                           and not any(item["lost"] for item in row["identity"].values())]
                selections[name] = min(choices, key=lambda key:(options[key]["point"]["fp"],float(key)),
                                       default=None)
            extra = dict(fit_dates=early_receipt["dates"], folds=folds, actual_updates_per_arm_seed=steps,
                         sample_slots={n:steps[n]*BATCH for n in ROUNDS}, actual_training_rows=len(labels),
                         training_ship=int(labels.sum()), training_explicit_nonship=int((~labels).sum()))
        else:
            lock = output / "lock.json"
            selections = read(lock)["selections"]
            extra = dict(lock_sha256=digest(lock))
        effective = {name:(opts[name][choice] if choice is not None else base)
                     for name,choice in selections.items()}
        r.engine.save(output / filename, dict(base=base,support=support,selections=selections,
                     effective=effective,fixed_options=opts,protocol_sha256=digest(HERE/"PROTOCOL_ZH.md"),
                     parent_sha256=digest(AFFINITY/filename),formal_confirmation_scored=False,**extra))
        print(phase,selections,{k:(v["point"]["tp"],v["point"]["fp"]) for k,v in effective.items()},flush=True)

    with TemporaryDirectory(prefix="west_early_spectrum_base_", dir=data) as tmp:
        upstream["run"](project,data,Path(tmp),observer=observer)
        for f in FILES:
            if (Path(tmp)/f).read_bytes() != (span["UPSTREAM"]/f).read_bytes():
                raise ValueError("Original gate stack changed")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("data",type=Path)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--materialize-training", type=Path, help=SUPPRESS)
    args = parser.parse_args()
    if args.materialize_training is not None:
        archive = args.materialize_training.resolve()
        if (archive.parent.parent != args.data.resolve()
                or not archive.parent.name.startswith("west_early_spectrum_")
                or archive.name != "training.npz" or archive.exists()):
            parser.error("Training scratch must be newly owned by this replay")
        materialize_training(args.project, args.data, archive)
        return
    if any((HERE/f).exists()!=args.verify for f in FILES):
        raise ValueError("Check receipts before running")
    with TemporaryDirectory(prefix="west_early_spectrum_",dir=args.data) as tmp:
        out=Path(tmp)
        run(args.project,args.data,out)
        for f in FILES:
            if args.verify:
                if (out/f).read_bytes() != (HERE/f).read_bytes():
                    raise ValueError(f"Independent replay differs: {f}")
            else:
                (out/f).replace(HERE/f)
    if args.verify:
        result = dict(byte_exact={f:digest(HERE/f) for f in FILES},formal_confirmation_scored=False)
        (HERE/"verification.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
