"""Weight early known below-threshold vessels in a paired ranking loss."""
from functools import cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("west_complete_exponent", PUBLIC / "west_rd_exponent_agreement/study.py")
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
shared = previous.shared
base = shared.base
FEATURES, EXPECTED_LATE = previous.FEATURES, previous.EXPECTED_LATE
exchanged = previous.exchanged
ARMS = ("point_only", "paired_prevalence", "balanced_weak", "balanced_weak_sham")
PAIR_PER_GROUP = 4
POINT_PER_CLASS = 4
CONTEXT_SCORE = .75
CONTEXT_GUARD = .35
PAIR_AMPLITUDE = .5
PAIR_TEMPERATURE = .25


def design(x, _arm):
    return np.ascontiguousarray(x[:, :-2])


def graph(margins, y, days, xy, guard):
    distance = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)*20.
    score_gap = np.abs(margins[:, None] - margins)
    guard_gap = np.abs(guard[:, None] - guard)
    admissible = ((days[:, None] == days) & (score_gap <= CONTEXT_SCORE) &
                  (guard_gap <= CONTEXT_GUARD) & y[:, None] & ~y)
    cost = (distance/12000.)**2 + (score_gap/CONTEXT_SCORE)**2 + (guard_gap/CONTEXT_GUARD)**2
    order = np.argsort(np.where(admissible, cost, np.inf), axis=1, kind="stable")
    nearest = {i: rows[admissible[i, rows]][:3] for i, rows in enumerate(order) if admissible[i].any()}
    pos = np.arange(len(y))
    weak = pos[y & (margins < 0)]
    strong = pos[y & (margins >= 0)]
    used_weak = np.asarray([i for i in weak if i in nearest], dtype=int)
    used_strong = np.asarray([i for i in strong if i in nearest], dtype=int)
    return nearest, admissible, distance, score_gap, guard_gap, weak, strong, used_weak, used_strong


def matching_sham(pos, neg, admissible, distance):
    # A nine-unit cost dominates any total improvement of the eight bounded geometric terms.
    changed = neg[:, None] != neg
    geometric = np.tanh(distance[np.ix_(pos, neg)] / 12000.)
    valid = admissible[np.ix_(pos, neg)]
    costs = np.where(valid, 9. * (~changed) - geometric, 1e6)
    rows, permutation = linear_sum_assignment(costs)
    assert np.array_equal(rows, np.arange(len(pos))) and valid[rows, permutation].all()
    return permutation


def batches(y, steps, seed, nearest, eligible, distances, weak, strong):
    rng = np.random.default_rng(seed)
    positives, negatives = np.flatnonzero(y), np.flatnonzero(~y)
    exposed, controls = [], []
    real_distances, sham_distances = [], []
    actual_switches = 0
    weak_switches = 0
    for _ in range(steps):
        pos = np.r_[rng.choice(weak, PAIR_PER_GROUP), rng.choice(strong, PAIR_PER_GROUP)]
        neg = np.asarray([rng.choice(nearest[i]) for i in pos])
        swapped = matching_sham(pos, neg, eligible, distances)
        exposed.append(np.r_[pos, neg, rng.choice(positives, POINT_PER_CLASS),
                             rng.choice(negatives, POINT_PER_CLASS)])
        controls.append(swapped)
        switched = neg[swapped] != neg
        actual_switches += int(np.count_nonzero(switched))
        weak_switches += int(np.count_nonzero(switched[:PAIR_PER_GROUP]))
        real_distances.extend(distances[pos, neg])
        sham_distances.extend(distances[pos, neg[swapped]])
    ids = np.asarray(exposed)
    switches = np.asarray(controls)
    assert (ids.shape, switches.shape) == ((steps, 24), (steps, 8))
    assert np.all(y[ids].sum(axis=1) == 12)
    if steps >= 300:
        print(f"Seed {seed}: reassigned {weak_switches}/{steps * PAIR_PER_GROUP} weak pairs and "
              f"{actual_switches-weak_switches}/{steps * PAIR_PER_GROUP} other pairs.", flush=True)
    return ids, switches, dict(
        exposure_sample_id_schedule_sha256=sha256(ids.astype("<i4").tobytes()).hexdigest(),
        nonship_counterpart_changes=actual_switches, total_pair_slots=steps * 8,
        actual_distance_median_m=float(np.median(real_distances)),
        sham_distance_median_m=float(np.median(sham_distances)))


def fit_pairs(matrix, margin, label, days, xy):
    rough = matrix[:, -5]
    nearest, admissible, distance, score_gap, guard_gap, weak, strong, used_weak, used_strong = graph(
        margin, label, days, xy, rough)
    pos_receipt = dict(
        all_threshold_below_ships=len(weak), all_threshold_at_or_above_ships=len(strong),
        eligible_below_ships=len(used_weak), eligible_at_or_above_ships=len(used_strong),
        eligible_known_nonships=int(admissible.any(axis=0).sum()), eligible_edges=int(admissible.sum()),
        eligibility_by_day={
            day: {"below_ships": int((days[weak] == day).sum()), "with_below_edges": int((days[used_weak] == day).sum()),
                  "above_ships": int((days[strong] == day).sum()), "with_above_edges": int((days[used_strong] == day).sum()),
                  "known_nonships": int(((days == day) & ~label).sum())}
            for day in np.unique(days)})
    print("Early-only pairing support:", pos_receipt, flush=True)
    if not len(used_weak) or not len(used_strong):
        raise ValueError("The predeclared hard-pair conditions have insufficient weak or strong support.")
    samples = torch.from_numpy(design(matrix, ARMS[0]))
    y = torch.from_numpy(label.astype(np.float32))
    old_score = torch.from_numpy(margin.astype(np.float32))
    natural_weight = len(used_weak) / (len(used_weak) + len(used_strong))
    weights = dict(paired_prevalence=natural_weight, balanced_weak=.5, balanced_weak_sham=.5)
    steps = ceil(300*len(y) / base.BATCH)
    fitted = {k: [] for k in ARMS}
    losses = {k: [] for k in ARMS}
    draws = {}
    for seed in base.SEEDS:
        sampled, reassign, receipt = batches(label, steps, seed, nearest, admissible, distance, used_weak, used_strong)
        draws[str(seed)] = receipt
        for arm in ARMS:
            torch.manual_seed(seed)
            model = nn.Sequential(nn.Linear(samples.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
            opt = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps-1, eta_min=base.LR*.01)
            for step, (rows, sham) in enumerate(zip(sampled, reassign, strict=True), 1):
                opt.zero_grad(set_to_none=True)
                logit = model(samples[rows]).squeeze(1)
                l_point = F.binary_cross_entropy_with_logits(logit, y[rows])
                loss = l_point
                if arm in weights:
                    final_score = old_score[rows[:16]] - PAIR_AMPLITUDE * torch.sigmoid(-logit[:16])
                    neg = final_score[8:16]
                    if arm == "balanced_weak_sham":
                        neg = neg[sham]
                    pair_loss = F.softplus((neg - final_score[:8]) / PAIR_TEMPERATURE)
                    w = weights[arm]
                    reduced = w*pair_loss[:4].mean() + (1-w)*pair_loss[4:].mean()
                    loss = .5*(l_point + reduced)
                loss.backward()
                opt.step()
                if step < steps:
                    schedule.step()
            fitted[arm].append(model.eval())
            losses[arm].append(float(loss.detach()))
    applied_sham = sum(z["nonship_counterpart_changes"] for z in draws.values())
    if applied_sham == 0:
        raise ValueError("The matched reassignment did not change any negative partner.")
    pos_receipt.update(
        fit_ships=int(label.sum()), fit_explicit_nonship=int((~label).sum()), updates=steps,
        sample_slots=steps*base.BATCH, equivalent_exposures=steps*base.BATCH/len(y), batch_size=base.BATCH,
        final_lr=opt.param_groups[0]["lr"], parameters=sum(p.numel() for p in model.parameters()),
        weak_weight=weights, actual_max_admissible_score_gap=float(score_gap[admissible].max()),
        actual_max_admissible_guard_gap=float(guard_gap[admissible].max()),
        per_seed_exposure=draws, last_batch_losses=losses)
    print(f"Trained {len(ARMS)} paired arms on {len(label)} examples for {steps} updates per seed.", flush=True)
    return {arm: (arm, trained) for arm, trained in fitted.items()}, pos_receipt


def check():
    margins = np.array([-.1, .2, .05, .37, .3])
    labels = np.array([True, True, False, False, False])
    days = np.array([0, 0, 0, 0, 1])
    xy = np.column_stack((np.array([0, 10, 7, 3, 0]), np.zeros(5)))
    nearest, allowed, distances, _, _, weak, strong, under, above = graph(margins, labels, days, xy, np.zeros(5))
    assert list(weak) == list(under) == [0] and list(strong) == list(above) == [1]
    assert not allowed[:, 4].any()
    p, n = np.array([0, 1]), np.array([2, 3])
    shuffled = matching_sham(p, n, allowed, distances)
    assert list(shuffled) == [1, 0]
    trials, permutation, receipt = batches(labels, 2, 11, nearest, allowed, distances, under, above)
    assert receipt["total_pair_slots"] == 16 and (len(trials), len(permutation)) == (2, 2)



def complete_replay(project, data, output):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    cfar = SimpleNamespace(**runpy.run_path(str(PUBLIC / "west_joshi_rd_cfar_baseline/cfar.py")))
    core, raw_training, ids, labels, _ = base.prepare_training(r, project, data)
    core.finish(np.vstack([raw for _, raw in raw_training]), ids, labels)
    import study_local as local

    ordinary, ordinary_fit = local.train(data, project)
    local_lock = base.read(base.confirm.LOCAL / "lock.json")
    assert ordinary_fit == local_lock["fit"]
    parent = base.read(base.neighbors.CONFIRM / "lock.json")["bases"]["local"]
    inherited = parent["methods"]["aligned_global"]["chosen"]
    cut = parent["frozen_threshold"]
    local_width = local_lock["selected"]["all_local"]["cal_recall80"]["strength"]
    inherited_width = inherited["width"]
    coverage = {}

    def frame_inputs(day, scope, raw=None):
        return base.detector_inputs(r, local, data, project, day, scope, raw, core, ordinary,
                                    inherited_width, local_width)

    input_train = [frame_inputs(day, "train", raw) for day, raw in raw_training]
    local_train = np.vstack([bank.variables[ready, 1:] for _, bank, _, ready in input_train])
    lo, med, hi = np.quantile(local_train, [.25, .5, .75], axis=0)
    spread = np.maximum(hi-lo, .125)

    def input_frame(day, scope, arrays):
        raw, bank, scores, ready = arrays
        hw = shared.read_observations(r, project, data, day, bank.calls)
        physical, counts = exchanged(hw, bank.calls[:, 0], ready)
        supported = np.isfinite(physical).all(axis=1)
        cov = dict(candidates=len(scores), old_support=int(ready.sum()), **counts)
        high = scores[:, 0] >= cut
        cov["inherited_above_cut"] = int(high.sum())
        cov["joint_above_cut"] = int((high & supported).sum())
        cov["joint_below_cut"] = int((~high & supported).sum())
        coverage[f"{day}_{scope}"] = cov
        design_rows = base.input_matrix(raw, bank, scores, cut, core, med, spread)
        assert np.isfinite(design_rows[supported]).all()
        matrix = np.column_stack((design_rows, physical.astype(np.float32)))
        if scope == "full":
            np.testing.assert_array_equal(bank.calls, r.engine.original(data, day, "full"))
            if day in EXPECTED_LATE:
                assert len(bank.calls) == EXPECTED_LATE[day]
        print(day, scope, cov, flush=True)
        return matrix, scores, bank.calls, supported

    train = [input_frame(day, "train", arrays) for (day, _), arrays in zip(raw_training, input_train, strict=True)]
    full = np.vstack([u[0] for u in train])
    score_train = np.concatenate([u[1][:, 0] for u in train])
    eligible_labels = np.concatenate([u[3] for u in train])[ids]
    selected, y = ids[eligible_labels], labels[eligible_labels]
    fit_day = np.concatenate([np.repeat(day, len(raw)) for day, raw in raw_training])[selected]
    xy = np.vstack([u[2][:, 1:] for u in train])[selected]
    fitted, details = fit_pairs(full[selected], score_train[selected]-cut, y, fit_day, xy)
    composition = {}
    for day in np.unique(fit_day):
        same_day = fit_day == day
        composition[day] = dict(ship=int((same_day & y).sum()), nonship=int((same_day & ~y).sum()),
                                below_cut=int((same_day & (score_train[selected] < cut)).sum()))

    def date(day):
        x, ranked, ordinary_calls, supported = input_frame(day, "full", frame_inputs(day, "full"))
        penalties = {arm: shared.score(x, head, False) for arm, head in fitted.items()}
        for value in penalties.values():
            assert np.all(value[~supported] == 0)
            assert np.all((value[supported] > 0) & (value[supported] <= 1))
        graph, _, _ = cfar.attach(r, data, project, day, "full",
                                  (ordinary_calls, ordinary_calls, None), day in local.EARLY)
        return graph, {"stacked": ranked}, penalties

    early = {day: date(day) for day in local.EARLY}
    early_ranking, _ = base.confirm.ranked(r, early, "stacked", "baseline", 0., cut)
    n, area = r.engine.EXPECTED_TRAIN_AND_LOCK
    s = r.engine.earlier_score
    base.neighbors.alignment.baseline_difference(inherited["point"], s.snapshot(early_ranking, cut, n, area))

    @cache
    def late():
        return {day: date(day) for day in local.LATE}

    training = dict(details=details, per_day=composition, seed_order=base.SEEDS, batch_size=base.BATCH)
    shared.recalibrate.study(r, cfar, early, late, cut, coverage, training, output,
                             methods=ARMS, widths=base.WIDTHS, protocol=HERE / "PROTOCOL_ZH.md")
    file = output / "results.json"
    report = shared.json.loads(file.read_bytes())
    assert sum(coverage[f"{d}_full"]["candidates"] for d in local.LATE) == 30606
    area, n = r.engine.SCOPES["full"]
    report["fixed_half_deduction"] = {}
    for arm in ARMS:
        rows, _ = base.confirm.ranked(r, late(), "stacked", arm, .5, cut)
        same = cfar.prefix_metrics(rows, ceil(.8*n))[1]
        report["fixed_half_deduction"][arm] = dict(
            inherited=s.snapshot(rows, cut, n, area), retrospective_same132=s.snapshot(rows, same, n, area))
    shared.write(file, report)


def run(project, data, output):
    previous.check()
    check()
    with patch.multiple(shared, ARMS=ARMS, NEW_FEATURES=FEATURES, measure=previous.measurement, design=design):
        complete_replay(project, data, output)


if __name__ == "__main__":
    with patch.multiple(shared, HERE=HERE, run=run):
        shared.main()

