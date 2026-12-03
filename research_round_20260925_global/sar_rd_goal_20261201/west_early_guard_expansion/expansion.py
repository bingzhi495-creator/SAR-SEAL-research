"""Use matching measured VH guard features to test early-label transfer."""
import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
for folder in ("west_rd_nonship_recalibration", "west_rd_verified_nonship_neighbors"):
    sys.path.insert(0, str(PUBLIC / folder))
import neighbors
import recalibrate

BATCH = 24
STEPS = 2088
SEEDS = (11, 29, 47)
LR = .0005
EARLY = ("20200511", "20200514", "20200706")
FIT = ("20200719", "20200724")
ARMS = {
    "july_only": ("july_only", "real"),
    "pooled": ("pooled", "real"),
    "source_balanced": ("source_balanced", "real"),
    "shuffled_auxiliary": ("source_balanced", "shuffled"),
    "original_score_only": ("source_balanced", "score"),
}
OUTPUTS = ("lock.json", "results.json", "common_half.json")


def batches(labels, days, auxiliary, *, seed, policy, steps=STEPS):
    rng = np.random.default_rng(seed)
    drawn = []
    for label in (False, True):
        match = labels == label
        unassisted = np.flatnonzero(match & ~auxiliary)
        if policy == "source_balanced":
            shapes = (steps, BATCH // 4)
            source = []
            weights = []
            for day in np.unique(days[auxiliary & match]):
                local = np.flatnonzero(match & auxiliary & (days == day))
                source.extend(local)
                weights.extend([1. / len(local)] * len(local))
            p = np.array(weights) / np.sum(weights)
            drawn += [rng.choice(unassisted, size=shapes), rng.choice(source, size=shapes, p=p)]
        else:
            rows = unassisted if policy == "july_only" else np.flatnonzero(match)
            drawn.append(rng.choice(rows, size=(steps, BATCH // 2)))
    return np.concatenate(drawn, axis=1)


def shuffle_auxiliary(x, days, auxiliary, *, seed):
    rng = np.random.default_rng(seed + 1000)
    out = x.copy()
    for day in np.unique(days[auxiliary]):
        rows = np.flatnonzero((days == day) & auxiliary)
        ordered = rows[np.argsort(x[rows, 0], kind="stable")]
        for group in np.array_split(ordered, 2):
            out[group, 1:] = x[rng.permutation(group), 1:]
    return out


def fit_models(x, y, days, auxiliary, *, arms=ARMS):
    labels = torch.from_numpy(y.astype(np.float32))
    results = dict()
    for name, (policy, view) in arms.items():
        models, losses, samples = [], [], []
        for seed in SEEDS:
            selected = batches(y, days, auxiliary, seed=seed, policy=policy)
            if view == "shuffled":
                values = shuffle_auxiliary(x, days, auxiliary, seed=seed)
            elif view == "score":
                values = x.copy()
                values[:, 1:] = 0.
            else:
                values = x
            inputs = torch.from_numpy(values)
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(inputs.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS - 1, eta_min=LR * .01)
            for step, rows in enumerate(selected, start=1):
                optimizer.zero_grad(set_to_none=True)
                z = model(inputs[rows]).squeeze(1)
                loss = F.binary_cross_entropy_with_logits(z, labels[rows])
                loss.backward()
                optimizer.step()
                if step < STEPS:
                    schedule.step()
            models.append(model.eval())
            losses.append(float(loss.detach()))
            samples.append({day: int(np.count_nonzero(days[selected] == day)) for day in np.unique(days)})
        results[name] = (models, losses, samples)
    return results


def normalized(x, center, spread):
    return np.tanh((x - center) / spread).astype(np.float32)


@torch.inference_mode()
def penalties(x, models, score_only):
    if score_only:
        x = x.copy()
        x[:, 1:] = 0.
    query = torch.from_numpy(x)
    return torch.cat([torch.sigmoid(-model(query)) for model in models], dim=1).mean(dim=1).numpy()


def counts(labels):
    return dict(ship=int(labels.sum()), explicit_nonship=int((~labels).sum()))


def july_data(r, measure, project, data):
    cohorts = {}
    for day in FIT:
        bank = r.engine.open_bank(data, project, day, "train")
        after = r.engine.original(data, day, "full")
        if set(map(tuple, bank.calls[:, 1:])) & set(map(tuple, after[:, 1:])):
            raise ValueError("July fitting and calibration candidates overlap.")
        rows, roles, _ = r.engine.labelled(data, project, day, bank.calls)
        admitted = (roles > 0) & (bank.calls[rows, 0] >= r.CUT)
        labels = roles[admitted] == 2
        calls = bank.calls[rows[admitted]]
        reading = measure(r, project, data, day, calls)
        cohorts[day] = (calls, labels, reading)
    return cohorts


def checked_auxiliary(archive, cutoff):
    with np.load(archive, allow_pickle=False) as source:
        days, calls, labels, observed = (source[name] for name in ("days", "calls", "labels", "features"))
    assert set(days) == set(EARLY) and len(labels) == 196 and labels.dtype == bool
    assert calls.shape == (len(labels), 3) and observed.shape == (len(labels), 3)
    assert np.isfinite(calls).all() and (calls[:, 0] >= cutoff).all()
    cohorts = {}
    expected = ((48, 14), (79, 37), (15, 3))
    for day, (ship, negative) in zip(EARLY, expected, strict=True):
        t = days == day
        c, y, f = calls[t], labels[t], observed[t]
        assert len(np.unique(c[:, 1:], axis=0)) == len(c)
        assert counts(y) == dict(ship=ship, explicit_nonship=negative)
        cohorts[day] = (c, y, f)
    return cohorts


def experiment(project, data, aux_file, output):
    def followup(r, cfar, early, original_late, cut, support, inherited, dest):
        guard = runpy.run_path(str(PUBLIC / "west_short_vh_guard_iq_prediction/guard_iq.py"))
        measure = guard["measure"]
        training = july_data(r, measure, project, data)
        training.update(checked_auxiliary(aux_file, r.CUT))
        x, labels, groups, admission = [], [], [], {}
        for day, (calls, y, f) in training.items():
            usable = np.isfinite(f).all(axis=1)
            x.append(np.column_stack((calls[usable, 0], f[usable])))
            labels.append(y[usable])
            groups.append(np.repeat(day, usable.sum()))
            admission[day] = dict(admitted_to_measure=counts(y), measured=counts(y[usable]))
        x, y, groups = np.vstack(x), np.concatenate(labels), np.concatenate(groups)
        auxiliary = np.isin(groups, EARLY)
        lo, center, hi = np.quantile(x[~auxiliary], [.25, .5, .75], axis=0)
        spread = np.maximum(hi - lo, .125)
        scaled = normalized(x, center, spread)
        heads = fit_models(scaled, y, groups, auxiliary)
        detail = {}
        for name, (models, losses, samples) in heads.items():
            used = ~auxiliary if name == "july_only" else np.ones(len(y), dtype=bool)
            parameters = sum(p.numel() for p in models[0].parameters())
            detail[name] = dict(available_labels=counts(y[used]), parameters=parameters,
                                equivalent_exposures=STEPS * BATCH / used.sum(),
                                last_batch_losses=losses, sample_slots_by_day=samples)

        def apply(frames):
            scored = {}
            for day, (graph, sources, _) in frames.items():
                original = r.engine.original(data, day, "full")
                base = sources["stacked"]
                np.testing.assert_array_equal(original[:, 1:], base[:, 1:])
                passed = (original[:, 0] >= r.CUT) & (base[:, 0] >= cut)
                calls = original[passed]
                readings = measure(r, project, data, day, calls)
                ok = np.isfinite(readings).all(axis=1)
                valid = np.flatnonzero(passed)[ok]
                values = normalized(np.column_stack((calls[ok, 0], readings[ok])), center, spread)
                scores = {}
                for name, (models, _, _) in heads.items():
                    p = np.zeros(len(base))
                    p[valid] = penalties(values, models, name == "original_score_only")
                    scores[name] = p
                fixed = base[:, 0] >= cut
                fixed[valid] = False
                fixed_roles = Counter(row[1] for row in graph.mark(base[fixed]))
                support[day].update(measured_shared_guard=int(ok.sum()), entered_raw_and_final_cuts=len(calls),
                                    inherited_high_alerts_outside_actionable_support=dict(sorted(fixed_roles.items())))
                scored[day] = graph, sources, scores
                print(day, int(ok.sum()), "eligible VH guards", flush=True)
            return scored

        @cache
        def late():
            return apply(original_late())

        receipt = dict(cohorts=admission, arms=detail, updates_per_seed=STEPS, batch=BATCH,
                       slots_per_seed=STEPS * BATCH, seeds=SEEDS, frozen_target_cohorts_excluded=True,
                       raw_gate=r.CUT)
        recalibrate.study(r, cfar, apply(early), late, cut, support, receipt, dest,
                          methods=tuple(ARMS), widths=(0., .0625, .125, .25, .5, 1., 2.),
                          protocol=HERE / "PROTOCOL_ZH.md")

        n = r.engine.SCOPES["full"][1]
        area = r.engine.SCOPES["full"][0]
        out = {}
        for method in ("baseline", *ARMS):
            width = 0. if method == "baseline" else .5
            ranked, _ = recalibrate.confirm.ranked(r, late(), "stacked", method, width, cut)
            _, target = cfar.prefix_metrics(ranked, ceil(.8 * n))
            snapshot = r.engine.earlier_score.snapshot
            out[method] = dict(width=width, frozen_origin_threshold=snapshot(ranked, cut, n, area),
                               retrospective_same_recall=snapshot(ranked, target, n, area))
        r.engine.save(dest / "common_half.json", dict(methods=out, formal_confirmation_scored=False))

    neighbors.run(project, data, output, calibrate_followup=followup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not args.verify and any((HERE / name).exists() for name in OUTPUTS):
        raise FileExistsError("Existing readout expansion receipts")

    with TemporaryDirectory(prefix="west_early_guard_", dir=args.data) as directory:
        work = Path(directory)
        aux = work / "auxiliary.npz"
        subprocess.run([sys.executable, "-B", str(PUBLIC / "west_early_shared_guard/guard_admission.py"),
                        str(args.project), str(args.data), "--temporary-npz", str(aux)], check=True)
        experiment(args.project, args.data, aux, work)
        if args.verify:
            digests = {}
            for name in OUTPUTS:
                b = (work / name).read_bytes()
                if b != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs for {name}")
                digests[name] = sha256(b).hexdigest()
            (HERE / "verification.json").write_text(json.dumps(dict(byte_exact=digests,
                                                                    formal_confirmation_scored=False), indent=2) + "\n",
                                                    encoding="utf8", newline="\n")
        else:
            for name in OUTPUTS:
                (work / name).replace(HERE / name)


if __name__ == "__main__":
    main()
