"""Train and replay a bounded bidirectional residual on fixed ordinary West RD proposals."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("west_power_agreement", PUBLIC / "west_rd_exponent_agreement/study.py")
prior = module_from_spec(spec)
spec.loader.exec_module(prior)
shared, base = prior.shared, prior.base
FILES = ("lock.json", "results.json")
EXPOSURE = 300
WIDTH = 1.
FIT_ARMS = ("union_physical", "union_availability", "short_only")
GATES = {
    "union_physical": ("union_physical", "union"),
    "union_availability": ("union_availability", "union"),
    "short_only": ("short_only", "short"),
    "union_weights_common_gate": ("union_physical", "common"),
    "union_weights_short_gate": ("union_physical", "short"),
}
CAL_TARGETS = {"high": "cal_recall80", "strict": "cal_strict", "joint": "area_precision90"}


def point_loss(final_margin, inherited_margin, target):
    return F.binary_cross_entropy_with_logits(final_margin, target)


def configure_cpu():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def features(inherited_margin, old_features, short_features, old_ok, short_ok, arm):
    if arm not in FIT_ARMS:
        raise ValueError(f"Unknown training arm {arm}")
    old_use = old_ok & (arm == "union_physical")
    short_use = short_ok & (arm != "union_availability")
    return np.column_stack((
        np.tanh(inherited_margin / 2.), short_ok, old_ok,
        np.where(old_use[:, None], old_features, 0.),
        np.where(short_use[:, None], short_features, 0.),
    )).astype(np.float32)


def score_copy(inherited, delta, mask):
    assert np.isfinite(delta).all() and np.all(abs(delta) <= WIDTH) and (delta[~mask] == 0).all()
    changed = inherited.copy()
    changed[mask, 0] += delta[mask]
    np.testing.assert_array_equal(changed[:, 1:], inherited[:, 1:])
    np.testing.assert_array_equal(changed[~mask], inherited[~mask])
    return changed


def check():
    margins = np.array([0., .1, -.1, 1.])
    old = np.array([[1.], [2.], [np.nan], [np.nan]])
    vh = np.array([[.2], [np.nan], [.3], [np.nan]])
    old_ok = np.isfinite(old[:, 0])
    short_ok = np.isfinite(vh[:, 0])
    union = features(margins, old, vh, old_ok, short_ok, "union_physical")
    score_only = features(margins, old, vh, old_ok, short_ok, "union_availability")
    short = features(margins, old, vh, old_ok, short_ok, "short_only")
    np.testing.assert_array_equal(union[:, :3], score_only[:, :3])
    np.testing.assert_array_equal(union[:, :3], short[:, :3])
    np.testing.assert_allclose(union[:, -2:], [[1., .2], [2., 0.], [0., .3], [0., 0.]])
    np.testing.assert_array_equal(score_only[:, -2:], np.zeros((4, 2)))
    np.testing.assert_array_equal(short[:, -2], np.zeros(4))
    baseline = np.column_stack((margins, np.arange(4), np.arange(4)))
    changed = score_copy(baseline, np.array([.2, -.5, .25, 0.]), old_ok | short_ok)
    np.testing.assert_allclose(changed[:, 0], [.2, -.4, .15, 1.])


def fit(designs, margin, labels, *, loss_fn=point_loss):
    assert set(np.unique(labels)) == {False, True} and min(labels.sum(), (~labels).sum()) >= 20
    matrices = {arm: torch.from_numpy(x) for arm, x in designs.items()}
    assert all(m.shape == next(iter(matrices.values())).shape for m in matrices.values())
    steps = ceil(EXPOSURE * len(labels) / base.BATCH)
    offset = torch.as_tensor(margin, dtype=torch.float32)
    target = torch.as_tensor(labels, dtype=torch.float32)
    models = {arm: [] for arm in matrices}
    losses = {arm: [] for arm in matrices}
    exposure = {}
    init = {}
    for seed in base.SEEDS:
        batches = base.balanced_batches(labels, seed, steps, base.BATCH)
        flat = batches.ravel()
        exposure[str(seed)] = dict(
            positive_slots=int(labels[flat].sum()), negative_slots=int((~labels[flat]).sum()),
            unique_fit_objects_seen=int(len(np.unique(flat))),
            batch_indices_sha256=sha256(batches.astype("<i8", copy=False).tobytes()).hexdigest(),
        )
        for arm, axes in matrices.items():
            torch.manual_seed(seed)
            head = nn.Sequential(nn.Linear(axes.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            signature = sha256(b"".join(p.detach().numpy().astype("<f4", copy=False).tobytes()
                                        for p in head.parameters())).hexdigest()
            assert init.setdefault(str(seed), signature) == signature
            opt = torch.optim.AdamW(head.parameters(), lr=base.LR, weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps-1, eta_min=base.LR*.01)
            for step, rows in enumerate(batches, 1):
                opt.zero_grad(set_to_none=True)
                delta = WIDTH * torch.tanh(head(axes[rows]).squeeze(1))
                loss = loss_fn(offset[rows] + delta, offset[rows], target[rows])
                loss.backward()
                opt.step()
                if step < steps:
                    schedule.step()
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite {arm} loss at seed {seed}")
            models[arm].append(head.eval())
            losses[arm].append(float(loss.detach()))
            print(f"Training {arm}, seed {seed}: {steps} updates ended.", flush=True)
    return models, dict(
        fit_ships=int(labels.sum()), fit_explicit_nonship=int((~labels).sum()),
        requested_rounds=EXPOSURE, equivalent_exposures=steps*base.BATCH/len(labels),
        batch_size=base.BATCH, updates=steps, sample_slots=steps*base.BATCH,
        parameters=sum(p.numel() for p in head.parameters()), initial_lr=base.LR,
        final_lr=opt.param_groups[0]["lr"], last_batch_losses=losses, exposure=exposure,
        initial_parameters_sha256=init, zero_initial_delta=True,
    )


@torch.inference_mode()
def predicted(models, axes, union):
    output = np.zeros((len(models), len(axes)))
    inputs = torch.from_numpy(axes[union])
    for idx, head in enumerate(models):
        output[idx, union] = (WIDTH * torch.tanh(head(inputs).squeeze(1))).numpy()
    return np.vstack((output.mean(axis=0), output))


def ranked(r, frames, arm, replica, gates=GATES):
    scored = {}
    options = {}
    for day, (graph, ordinary, deltas, supports) in frames.items():
        if arm == "baseline":
            corrected = ordinary
            options[day] = {"scored": 0, "raises": 0, "lowers": 0}
        else:
            _, support = gates[arm]
            mask = supports[support]
            delta = np.where(mask, deltas[arm][replica], 0.)
            corrected = score_copy(ordinary, delta, mask)
            options[day] = dict(scored=int(mask.sum()), raises=int((delta > 0).sum()), lowers=int((delta < 0).sum()))
        scored[day] = graph.mark(corrected)
    return r.engine.rank_inputs(scored), options


def run(project, data, output, *, loss_fn=point_loss, objective="point_bce",
        protocol=HERE / "PROTOCOL_ZH.md", fit_arms=FIT_ARMS, union_readouts=None, select_early=None):
    check()
    prior.check()
    if not fit_arms or any(arm not in FIT_ARMS for arm in fit_arms):
        raise ValueError("Please use the registered feature branches")
    readouts = union_readouts or {}
    if readouts and ("union_physical" not in fit_arms or set(readouts) & (GATES.keys() | {"baseline"})):
        raise ValueError("New union readouts require the physical model and unused arm names.")
    gates = GATES | {name: ("union_physical", "union") for name in readouts}
    arms = ("baseline", *(arm for arm, (model, _) in gates.items() if model in fit_arms))
    replicas = ("ensemble", *(str(seed) for seed in base.SEEDS))
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    core, raw_training, ids, labels, label_receipt = base.prepare_training(r, project, data)
    core.finish(np.vstack([raw for _, raw in raw_training]), ids, labels)
    import study_local as local

    old_models, ordinary_fit = local.train(data, project)
    local_lock = base.read(base.confirm.LOCAL / "lock.json")
    assert ordinary_fit == local_lock["fit"]
    upstream = base.read(base.neighbors.CONFIRM / "lock.json")["bases"]["local"]
    high = upstream["frozen_threshold"]
    inherited = upstream["methods"]["aligned_global"]["chosen"]
    inherited_width = inherited["width"]
    old_point_lock = base.read(PUBLIC / "west_rd_weak_positive_pair_weight/lock.json")
    strict = old_point_lock["methods"]["baseline"]["selected_strict"]["cal_strict"]["threshold"]
    local_width = local_lock["selected"]["all_local"]["cal_recall80"]["strength"]
    coverage = {}

    def upstream_inputs(day, scope, raw=None):
        return base.detector_inputs(r, local, data, project, day, scope, raw, core, old_models,
                                    inherited_width, local_width)

    train_inputs = {day: upstream_inputs(day, "train", raw) for day, raw in raw_training}
    train_local = np.vstack([bank.variables[old_ok, 1:] for _, bank, _, old_ok in train_inputs.values()])
    q1, med, q3 = np.quantile(train_local, [.25, .5, .75], axis=0)
    spread = np.maximum(q3-q1, .125)

    def prepared(day, scope, record):
        raw, bank, scores, old_ok = record
        with patch.multiple(shared, NEW_FEATURES=prior.FEATURES, measure=prior.measurement):
            wave = shared.read_observations(r, project, data, day, bank.calls)
        short_ok = np.isfinite(wave).all(axis=1)
        matched, _ = prior.exchanged(wave, bank.calls[:, 0], old_ok)
        common = np.isfinite(matched).all(axis=1)
        ordinary = base.input_matrix(raw, bank, scores, high, core, med, spread)[:, 1:]
        assert np.isfinite(ordinary[old_ok]).all()
        assert np.all(~common | (short_ok & old_ok))
        supports = dict(old=old_ok, short=short_ok, common=common, union=old_ok | short_ok)
        margin = scores[:, 0] - high
        design = {arm: features(margin, ordinary, wave[:, :5], old_ok, short_ok, arm) for arm in fit_arms}
        assert all(np.isfinite(x).all() for x in design.values())
        if scope == "full":
            np.testing.assert_array_equal(bank.calls, r.engine.original(data, day, "full"))
            if day in prior.EXPECTED_LATE:
                assert len(bank.calls) == prior.EXPECTED_LATE[day]
        totals = {k: int(v.sum()) for k, v in supports.items()}
        coverage[f"{day}_{scope}"] = dict(candidates=len(scores), supports=totals,
                                         above_old_high={k: int((v & (margin >= 0)).sum()) for k, v in supports.items()})
        print(day, scope, coverage[f"{day}_{scope}"], flush=True)
        return design, scores, bank.calls, supports

    train = {day: prepared(day, "train", arrays) for day, arrays in train_inputs.items()}
    support = {key: np.concatenate([u[3][key] for u in train.values()]) for key in ("short", "old", "common", "union")}
    choose = support["union"][ids]
    selected, y = ids[choose], labels[choose]
    fit_score = np.concatenate([u[1][:, 0] for u in train.values()])[selected]
    design_rows = {arm: np.vstack([u[0][arm] for u in train.values()])[selected] for arm in fit_arms}
    day_ids = np.concatenate([np.repeat(day, len(raw)) for day, raw in raw_training])[selected]
    composition = {}
    for day in train:
        group = day_ids == day
        rowset = selected[group]
        availability = {name: int(v[rowset].sum()) for name, v in support.items()}
        composition[day] = dict(ship=int((group & y).sum()), explicit_nonship=int((group & ~y).sum()),
                                below_old_high_ship=int((group & y & (fit_score < high)).sum()),
                                below_old_high_nonship=int((group & ~y & (fit_score < high)).sum()),
                                availability=availability)
    print(f"Fit population: {len(y)} examples, {int(y.sum())} ships, {int((~y).sum())} explicit nonships.", flush=True)
    models, training = fit(design_rows, fit_score - high, y, loss_fn=loss_fn)
    training.update(composition=composition, inherited_fit_labels=label_receipt, seed_order=base.SEEDS,
                    fitted_arms=fit_arms)

    def date(day, early):
        design, ordinary, calls, supports = prepared(day, "full", upstream_inputs(day, "full"))
        master = {arm: predicted(heads, design[arm], supports["union"]) for arm, heads in models.items()}
        deltas = {arm: master[gates[arm][0]] for arm in arms if arm != "baseline"}
        if readouts:
            diagnostics = {}
            for arm, readout in readouts.items():
                deltas[arm], diagnostics[arm] = readout(master["union_physical"], ordinary[:, 0] - high, supports)
            coverage[f"{day}_full"]["union_readouts"] = diagnostics
        graph, _, _ = cfar.attach(r, data, project, day, "full", (calls, calls, None), early)
        return graph, ordinary, deltas, supports

    api = r.engine.earlier_score
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    early = {day: date(day, True) for day in local.EARLY}
    early_baseline = ranked(r, early, "baseline", 0, gates)[0]
    base.neighbors.alignment.baseline_difference(inherited["point"], api.snapshot(early_baseline, high, n, area))

    def variants(arm):
        return enumerate(replicas if arm != "baseline" else ("ensemble",))

    def calibration(arm):
        out = {}
        for idx, replica in variants(arm):
            ranking = ranked(r, early, arm, idx, gates)[0]
            selected_cuts = api.summarize(ranking, n, area)
            out[replica] = {key: api.snapshot(ranking, selected_cuts[value], n, area)
                            for key, value in CAL_TARGETS.items()}
        return out

    calibrated = {arm: calibration(arm) for arm in arms}
    selection = {} if select_early is None else {"selected_early": select_early(calibrated)}
    assert calibrated["baseline"]["ensemble"]["high"]["threshold"] == high
    assert calibrated["baseline"]["ensemble"]["strict"]["threshold"] == strict
    lock = output / "lock.json"
    shared.write(lock, dict(
        protocols_sha256=sha256(protocol.read_bytes()).hexdigest(), objective=objective,
        width=WIDTH, training=training, arms=arms, gates={arm: gates[arm] for arm in arms[1:]},
        calibration=calibrated, early_coverage=coverage.copy(), early_reference_ships=n,
        early_area_km2=area, baseline_high=high, baseline_strict=strict,
        inherited_model_width=inherited_width, old_local_width=local_width,
        late_reference_read_before_lock=False, formal_confirmation_scored=False, **selection,
    ))
    print("July-only high, strict and joint thresholds locked before late access.", flush=True)

    late = {day: date(day, False) for day in local.LATE}
    area, n = r.engine.SCOPES["full"]
    assert sum(len(u[1]) for u in late.values()) == 30606
    expected = dict(common=17884, short=25437, union=25537)
    for name, count in expected.items():
        assert sum(u[3][name].sum() for u in late.values()) == count

    def replay(arm):
        out = {}
        for idx, replica in variants(arm):
            ranking, calls = ranked(r, late, arm, idx, gates)
            thresholds = api.summarize(ranking, n, area)
            same132 = cfar.prefix_metrics(ranking, ceil(.8*n))[1]
            out[replica] = dict(modifications=calls, inherited_high=api.snapshot(ranking, high, n, area),
                                inherited_strict=api.snapshot(ranking, strict, n, area),
                                late_same132=api.snapshot(ranking, same132, n, area),
                                late_area=api.snapshot(ranking, thresholds["area"], n, area),
                                late_area_precision90=api.snapshot(ranking, thresholds["area_precision90"], n, area))
            for key, point in calibrated[arm][replica].items():
                out[replica][f"july_{key}"] = api.snapshot(ranking, point["threshold"], n, area) if point else None
        return out

    summary = {arm: replay(arm) for arm in arms}
    high_count = summary["baseline"]["ensemble"]["inherited_high"]
    strict_count = summary["baseline"]["ensemble"]["inherited_strict"]
    assert (high_count["tp"], high_count["fp"], strict_count["tp"], strict_count["fp"]) == (136, 538, 28, 46)
    shared.write(output / "results.json", dict(
        report=summary, coverage=coverage, objective=objective, actual_area_km2=area, reference_ships=n,
        match_radius_m=200, whole_candidate_count=30606, allowed_charged_extra=int(area//1000),
        lock_sha256=sha256(lock.read_bytes()).hexdigest(), formal_confirmation_scored=False,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Preserve the committed signed-residual results.")
    configure_cpu()
    with TemporaryDirectory(prefix="west_signed_union_", dir=HERE) as scratch:
        output = Path(scratch)
        run(args.project, args.data, output)
        if args.verify:
            hashes = {}
            for name in FILES:
                payload = (output / name).read_bytes()
                if payload != (HERE / name).read_bytes():
                    raise ValueError(f"Independent matched-budget replay differs in {name}.")
                hashes[name] = sha256(payload).hexdigest()
            shared.write(HERE / "verification.json", dict(byte_exact=hashes, formal_confirmation_scored=False))
        else:
            for name in FILES:
                (output / name).replace(HERE / name)
