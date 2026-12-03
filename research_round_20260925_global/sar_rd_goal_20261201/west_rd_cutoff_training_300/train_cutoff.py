"""Match 300 exposure rounds for direct and cutoff-aware RD confirmation."""
import argparse
from hashlib import sha256
import json
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_rd_verified_nonship_neighbors"))

import neighbors
from neighbors import confirm
from prototypes import prepare_training, read
balanced_batches = runpy.run_path(str(PUBLIC / "native_rd_parent_teacher/models.py"))["balanced_batches"]

ARMS = ("binary", "fixed_margin", "margin_without_physics")
WIDTHS = (0., .0625, .125, .25, .5, 1., 2.)
BATCH = 24
SEEDS = (11, 29, 47)
LR = .0005


def input_matrix(raw, bank, base, cut, core, local_center, local_spread):
    margins = base[:, 0] - cut
    physics = np.nan_to_num(np.tanh((raw - core.center) / core.spread), nan=0.)
    measures = np.tanh((bank.variables[:, 1:] - local_center) / local_spread)
    signs = np.isfinite(raw).astype(float)
    matrix = np.column_stack((np.tanh(margins / 2.), physics, measures, signs))
    return matrix.astype(np.float32)


def mask_physics(x, control):
    if not control:
        return x
    copy = x.copy()
    copy[:, 1:13] = 0.
    return copy


def detector_inputs(r, local, data, project, day, scope, raw, core, models, first, local_width):
    matrix = core.condition["load_matrix"](r.engine, data, project, day, scope)
    bank = local.open_bank(data, project, day, scope)
    np.testing.assert_array_equal(bank.calls, matrix.calls)
    if raw is None:
        raw = core.measurements(r, project, data, day, matrix)
    ranked = core.predict(raw)[:, 0]
    local_view = local.correction(bank.calls, bank.valid, local.local_design(bank.variables), models["local"], local_width)
    base = confirm.demote(local_view, confirm.veto(ranked, bank.calls[:, 0], r.CUT, False), first)
    ready = bank.valid & np.isfinite(ranked)
    return raw, bank, base, ready


def fit_students(x, margin, y, *, exposure_rounds=300):
    labels = torch.as_tensor(y, dtype=torch.float32)
    margins = torch.as_tensor(margin, dtype=torch.float32)
    reference_steps = ceil(300 * len(y) / BATCH)
    steps = ceil(exposure_rounds * len(y) / BATCH)
    models = {name: [] for name in ARMS}
    losses = {name: [] for name in ARMS}
    for seed in SEEDS:
        batches = balanced_batches(y, seed, reference_steps, BATCH)[:steps]
        if steps > reference_steps:
            extension = balanced_batches(y, seed + 1000, steps - reference_steps, BATCH)
            batches = np.vstack((batches, extension))
        for method in ARMS:
            axes = torch.from_numpy(mask_physics(x, method == "margin_without_physics"))
            torch.manual_seed(seed)
            head = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
            opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps - 1, eta_min=LR * .01)
            for step, rows in enumerate(batches, start=1):
                opt.zero_grad(set_to_none=True)
                z = head(axes[rows]).squeeze(1)
                if method != "binary":
                    z = (margins[rows] - 2. * torch.sigmoid(-z)) / .25
                loss = F.binary_cross_entropy_with_logits(z, labels[rows])
                loss.backward()
                opt.step()
                if step < steps:
                    schedule.step()
            models[method].append(head.eval())
            losses[method].append(float(loss.detach()))
    return models, dict(updates=steps, sample_slots=steps*BATCH, equivalent_exposures=steps*BATCH/len(y),
                        parameters=sum(p.numel() for p in models[ARMS[0]][0].parameters()),
                        last_batch_losses=losses, final_lr=opt.param_groups[0]["lr"])


@torch.inference_mode()
def score(x, models, control):
    values = torch.from_numpy(mask_physics(x, control))
    return torch.mean(torch.cat([torch.sigmoid(-model(values)) for model in models], dim=1), dim=1).numpy()


def run(project, data, output, *, followup=None, exposure_rounds=300):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / s) for s in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    core, measured, indices, labels, _ = prepare_training(r, project, data)
    core.finish(np.vstack([raw for _, raw in measured]), indices, labels)
    import study_local as local

    models, local_fit = local.train(data, project)
    local_lock = read(confirm.LOCAL / "lock.json")
    if local_fit != local_lock["fit"]:
        raise ValueError("Existing local fitting receipt changed")
    parent = read(neighbors.CONFIRM / "lock.json")["bases"]["local"]
    inherited = parent["methods"]["aligned_global"]["chosen"]
    cut, first = parent["frozen_threshold"], inherited["width"]
    local_width = local_lock["selected"]["all_local"]["cal_recall80"]["strength"]

    records = [detector_inputs(r, local, data, project, day, "train", raw, core, models, first, local_width)
               for day, raw in measured]
    local_train = np.vstack([bank.variables[ready, 1:] for _, bank, _, ready in records])
    low, med, high = np.quantile(local_train, [.25, .5, .75], axis=0)
    spread = np.maximum(high - low, .125)
    full = np.vstack([input_matrix(raw, bank, base, cut, core, med, spread) for raw, bank, base, _ in records])
    margins = np.concatenate([base[:, 0] - cut for _, _, base, _ in records])
    supported = np.concatenate([ready for _, _, _, ready in records])
    keep = supported[indices] & (margins[indices] >= 0.)
    selected = indices[keep]
    fitted, details = fit_students(full[selected], margins[selected], labels[keep],
                                   exposure_rounds=exposure_rounds)
    fit_days = np.concatenate([np.repeat(day, len(raw)) for day, raw in measured])[selected]
    fit = {day: dict(ships=int(labels[keep][fit_days == day].sum()),
                     explicit_nonship=int((~labels[keep][fit_days == day]).sum())) for day in np.unique(fit_days)}
    support = {}

    def frame(day):
        raw, bank, base, ready = detector_inputs(r, local, data, project, day, "full", None, core, models, first, local_width)
        admitted = ready & (base[:, 0] >= cut)
        x = input_matrix(raw, bank, base, cut, core, med, spread)
        penalties = {}
        for name in ARMS:
            p = np.zeros(len(base))
            p[admitted] = score(x[admitted], fitted[name], name == "margin_without_physics")
            penalties[name] = p
        graph, _, _ = cfar.attach(r, data, project, day, "full", (bank.calls, bank.calls, None), day in local.EARLY)
        support[day] = dict(candidates=len(base), measured=int(ready.sum()), baseline_admitted=int((base[:, 0]>=cut).sum()),
                            scored_admitted=int(admitted.sum()))
        print(day, support[day], flush=True)
        return graph, {"stacked": base}, penalties

    api = r.engine.earlier_score
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    early = {day: frame(day) for day in local.EARLY}
    baseline_rows, _ = confirm.ranked(r, early, "stacked", "baseline", 0., cut)
    baseline = api.snapshot(baseline_rows, cut, n, area)
    neighbors.alignment.baseline_difference(inherited["point"], baseline)
    if followup is not None:
        def late_frames():
            return {day: frame(day) for day in local.LATE}

        training = dict(details=details, per_day=fit, seed_order=SEEDS, batch_size=BATCH)
        return followup(r, cfar, early, late_frames, cut, support, training, output)

    locked = {}
    for name in ARMS:
        trials = []
        for width in WIDTHS:
            ranking, _ = confirm.ranked(r, early, "stacked", name, width, cut)
            candidate = api.snapshot(ranking, cut, n, area)
            trials.append(dict(width=width, point=candidate,
                               retains_daily_ships=confirm.preserves_daily_hits(candidate, baseline)))
        picked = min((v for v in trials if v["retains_daily_ships"]),
                     key=lambda v: (v["point"]["breakdown"].get("explicit_nonship", 0), v["point"]["fp"], v["width"]))
        locked[name] = dict(chosen=picked, trials=trials)

    lock = output / "lock.json"
    r.engine.save(lock, dict(
        baseline=baseline, training=details, training_classes=fit, seed_order=SEEDS, batch_size=BATCH,
        support=support.copy(), methods=locked, common_cut=cut, late_references_used_to_lock=False,
        protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(), formal_confirmation_scored=False,
    ))
    print("Confirmed-nonship cutoff students prelocked.", flush=True)
    late = {day: frame(day) for day in local.LATE}
    area, n = r.engine.SCOPES["full"]

    def inspect(name, width):
        ranking, emitted = confirm.ranked(r, late, "stacked", name, width, cut)
        target = cfar.prefix_metrics(ranking, ceil(.8 * n))[1]
        bound = api.summarize(ranking, n, area)
        return dict(width=width, frozen=api.snapshot(ranking, cut, n, area), emitted=emitted,
                    same132=api.snapshot(ranking, target, n, area), area_budget=api.snapshot(ranking, bound["area"], n, area),
                    area_budget_precision90=api.snapshot(ranking, bound["area_precision90"], n, area))

    initial = inspect("baseline", 0.)
    base_history = read(neighbors.CONFIRM / "results.json")["arms"]["local"]["aligned_global"]["locked"]["frozen"]
    neighbors.alignment.baseline_difference(base_history, initial["frozen"])
    results = {name: dict(locked=inspect(name, item["chosen"]["width"]), common_half=inspect(name, .5))
               for name, item in locked.items()}
    r.engine.save(output / "results.json", dict(
        baseline=initial, methods=results, support=support, actual_area_km2=area, reference_ships=n,
        lock_sha256=sha256(lock.read_bytes()).hexdigest(), formal_confirmation_scored=False,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    names = ("lock.json", "results.json")
    if not args.verify and any((HERE / name).exists() for name in names):
        raise FileExistsError("Existing frozen cutoff-training receipt")
    with TemporaryDirectory(prefix="west_cutoff300_", dir=args.data) as root:
        destination = Path(root)
        run(args.project, args.data, destination)
        if args.verify:
            digests = {}
            for name in names:
                p = (destination / name).read_bytes()
                if p != (HERE / name).read_bytes():
                    raise ValueError(f"Independent CPU replay differs in {name}")
                digests[name] = sha256(p).hexdigest()
            (HERE / "verification.json").write_text(json.dumps(dict(byte_exact=digests, formal_confirmation_scored=False),
                                                               indent=2) + "\n", encoding="utf8")
        else:
            for name in names:
                (destination / name).replace(HERE / name)


if __name__ == "__main__":
    main()
