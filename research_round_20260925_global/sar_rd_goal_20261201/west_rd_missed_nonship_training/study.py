"""Admit physically read, uniquely matched missed training nonships."""
import argparse
import ast
from collections import defaultdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import ceil
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
spec = spec_from_file_location("training_rescue_parent", PUBLIC/"west_rd_signed_union/study.py")
parent = module_from_spec(spec)
spec.loader.exec_module(parent)
base, io = parent.base, parent.shared
ARMS = ("union_physical", "rescue_frequency", "rescue_real")
RADIUS = (50., 100., 200.)
MAX_NEAREST = 8
BLOCK = 512
FILES = ("intake.json", *parent.FILES)


def empirical_veto(known, query):
    source = np.sort(known[np.isfinite(known)])
    assert len(source)
    output = np.zeros(len(query))
    ok = np.isfinite(query)
    left = np.searchsorted(source, query[ok], side="left")
    right = np.searchsorted(source, query[ok], side="right")
    output[ok] = np.maximum(0., 1. - 2.*(left + right)/len(source))
    return output


def tile_name(rc):
    return f"{rc[0]//BLOCK*BLOCK}_{rc[1]//BLOCK*BLOCK}.npz"


def reference_cells(events, grid, student):
    x, y, z = events.T
    longitude = np.rad2deg(np.arctan2(y, x))
    latitude = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
    easting = student.product_truth.__globals__["utm"](longitude, latitude, grid.zone)
    col, row = np.floor((easting-grid.origin)/[20., -20.]).astype(int).T
    return np.column_stack((row, col))


def by_tile(rc):
    result = defaultdict(list)
    for i, pos in enumerate(rc):
        result[tile_name(pos)].append(i)
    return result


class GridSite:
    def __init__(self, root, ordinary, describe, cnn_patch, networks):
        self.root, self.ordinary = root, ordinary
        self.describe, self.cnn_patch, self.nets = describe, cnn_patch, networks
        self.files = set(json.loads(ordinary(root/"grid.json").read_text(encoding="utf8"))["files"])

    def mask(self, sites):
        covered = np.zeros(len(sites), bool)
        for name, idx in by_tile(sites).items():
            if name not in self.files:
                continue
            with np.load(self.ordinary(self.root/name), allow_pickle=False) as f:
                local = sites[idx] - f["offset"]
                y, x = local.T
                a, b, h, w = f["core"]
                assert ((y >= a) & (y < a+h) & (x >= b) & (x < b+w)).all()
                covered[idx] = f["domain"][y, x]
        return covered

    @torch.inference_mode()
    def measure(self, sites):
        calls = np.column_stack((np.full(len(sites), np.nan), sites))
        scale = np.full((len(sites), 10), np.nan)
        supports = np.zeros(len(sites), dtype=bool)
        for name, idx in by_tile(sites).items():
            with np.load(self.ordinary(self.root/name), allow_pickle=False) as f:
                loc = sites[idx] - f["offset"]
                fields = np.stack((f["vh"], f["vv"]))
                domain = f["domain"]
            assert domain[tuple(loc.T)].all()
            scale[idx], supports[idx] = self.describe(domain, fields.astype("f8"), loc)
            for k in range(0, len(idx), 24):
                local = loc[k:k+24]
                axes = torch.from_numpy(np.stack([self.cnn_patch(fields, p) for p in local]))
                output = torch.stack([net(axes) for net in self.nets]).mean(0)[:, 0]
                calls[np.asarray(idx[k:k+24]), 0] = output[:, 25, 25].numpy()
        assert np.isfinite(calls).all() and np.isfinite(scale).all()
        return calls, scale, supports


def proposals(day, grid_site, student, source, old_calls, old_supported):
    grid, events, roles, admitted = source
    original = old_calls[:, 1:].astype(int)
    tree = cKDTree(events)
    dist, ids = tree.query(grid(*original.T), k=2)
    linked = (dist[:, 0] <= 200.) & (dist[:, 1] > 200.) & admitted[ids[:, 0]] & old_supported
    missed = np.setdiff1d(np.flatnonzero(admitted & (roles == 1)), ids[linked, 0])
    centers = reference_cells(events[missed], grid, student)
    n = np.arange(-11, 12)
    dr, dc = np.meshgrid(n, n, indexing="ij")
    offsets = np.column_stack((dr.ravel(), dc.ravel()))
    position = (centers[:, None, :] + offsets).reshape(-1, 2)
    ref_idx = np.repeat(missed, len(offsets))
    chord, neighbor = tree.query(grid(*position.T), k=2)
    wanted = (chord[:, 0] <= 200.) & (neighbor[:, 0] == ref_idx)
    unique = wanted & (chord[:, 1] > 200.)
    interior = ((position % BLOCK >= 32) & (position % BLOCK < 480)).all(axis=1)
    block_train = np.array([student.product_truth.__globals__["split"](day, a, b)
                            for a, b in position], dtype=bool)
    unique_position, inverse = np.unique(position[unique & interior & block_train], axis=0, return_inverse=True)
    data_ok = grid_site.mask(unique_position)
    visible = np.zeros(len(position), dtype=bool)
    visible[unique & interior & block_train] = data_ok[inverse]
    old_at = {tuple(p) for p in original}
    added = visible.copy()
    added[visible] &= np.array([tuple(p) not in old_at for p in position[visible]], dtype=bool)
    chosen = []
    for ref in missed:
        subset = np.flatnonzero(added & (ref_idx == ref))
        rank = np.lexsort((position[subset, 1], position[subset, 0], chord[subset, 0]))
        chosen.extend(subset[rank[:MAX_NEAREST]])
    chosen = np.asarray(chosen, dtype=int)
    assert len(np.unique(position[chosen], axis=0)) == len(chosen)
    receipt = dict(
        training_explicit_nonships=int((admitted & (roles == 1)).sum()), identities_without_original_supported_unique=len(missed),
        geometry={str(w): dict(
            any_author_nearest=int(len(np.unique(ref_idx[wanted & (chord[:, 0] <= w)]))),
            unique_rule=int(len(np.unique(ref_idx[unique & (chord[:, 0] <= w)]))),
            original_train_guard=int(len(np.unique(ref_idx[unique & interior & block_train & (chord[:, 0] <= w)]))),
            observed_grid=int(len(np.unique(ref_idx[visible & (chord[:, 0] <= w)]))),
            new_observed_grid=int(len(np.unique(ref_idx[added & (chord[:, 0] <= w)]))),
        ) for w in RADIUS}, radii_tested_m=RADIUS, eight_max_observations_per_reference=MAX_NEAREST,
    )
    return position[chosen], ref_idx[chosen], chord[chosen, 0], receipt


def original_local_measure():
    # Reuse the pure arithmetic without importing the old command-line entry points.
    path = PUBLIC/"rd_local_scale_rank/scale_rank.py"
    names = {"RADIUS", "CENTRE", "GRID", "DISTANCE2", "NEAR", "FAR"}
    nodes = ast.parse(path.read_bytes(), filename=str(path)).body
    targets = [n for n in nodes if
               (isinstance(n, ast.Assign) and n.targets[0].id in names)
               or (isinstance(n, ast.FunctionDef) and n.name in ("read_window", "describe"))]
    scoped = {"np": np}
    exec(compile(ast.Module(body=targets, type_ignores=[]), str(path), "exec"), scoped)
    return scoped["describe"]

def feature_augmentation(records, project, data, output):
    import student
    from fit_budget import channels

    contrast = original_local_measure()
    deblend = runpy.run_path(str(PUBLIC/"west_crowded_second_peak/deblend.py"))
    nets = deblend["models"](next(iter(records.values()))[0], project, data)
    cut = base.read(base.neighbors.CONFIRM / "lock.json")["bases"]["local"]["frozen_threshold"]
    local_values = np.vstack([bank.variables[ready, 1:] for _, _, _, _, _, _, (_, bank, _, ready) in records.values()])
    q1, median, q3 = np.quantile(local_values, [.25, .5, .75], axis=0)
    spread = np.maximum(q3-q1, .125)
    additions, coverage, train_raw_margin = [], {}, []
    for day, record in records.items():
        r, local, core, old_models, original_width, local_width, (old_raw, old_bank, old_base, ready) = record
        grid_site = GridSite(data/"dense_polar_channels"/day, r.engine.audit.ordinary,
                             contrast, deblend["patch"], nets)
        official = student.product_truth(data, project, day)
        calls, features, observed = grid_site.measure(old_bank.calls[::251, 1:].astype(int))
        old_condition = core.condition["load_matrix"](r.engine, data, project, day, "train")
        np.testing.assert_array_equal(old_condition.calls, old_bank.calls)
        max_error = float(np.max(abs(calls[:, 0] - old_bank.calls[::251, 0])))
        np.testing.assert_allclose(features, old_condition.fields[::251], rtol=0, atol=2e-12)
        np.testing.assert_array_equal(observed, old_condition.valid[::251])
        assert max_error < 2e-5
        score_ecdf = core.predict(old_raw)[:, 0]
        unchanged_veto = base.confirm.veto(score_ecdf, old_bank.calls[:, 0], r.CUT, False)
        np.testing.assert_allclose(empirical_veto(score_ecdf, score_ecdf), unchanged_veto, rtol=0, atol=3e-16)
        recalc = local.correction(old_bank.calls, old_bank.valid, local.local_design(old_bank.variables),
                                  old_models["local"], local_width)
        np.testing.assert_array_equal(base.confirm.demote(recalc, unchanged_veto, original_width), old_base)
        with patch.multiple(parent.shared, NEW_FEATURES=parent.prior.FEATURES, measure=parent.prior.measurement):
            old_wave = parent.shared.read_observations(r, project, data, day, old_bank.calls)
        old_short = np.isfinite(old_wave).all(axis=1)
        train_raw_margin.append((old_base[:, 0]-cut, old_short, ready))
        # Exclude references already supported by the complete signed model, including short-only cases.
        positions, targets, distances, detail = proposals(day, grid_site, student, official,
                                                           old_bank.calls, ready | old_short)
        receipt = dict(detail,
                       original_cnn_logits_max_abs_error=max_error, original_grid_fields_match=True,
                       original_effective_score_paths_match=True)
        if len(positions):
            grid_calls, scale_features, valid = grid_site.measure(positions)
            matrix = core.condition["Matrix"](grid_calls, scale_features, valid)
            full_raw = core.measurements(r, project, data, day, matrix)
            own_core = core.predict(full_raw)[:, 0]
            old_ok = valid & np.isfinite(own_core)
            local_bank = type(old_bank)(grid_calls, valid,
                                        np.column_stack((grid_calls[:, 0], scale_features[:, :2].mean(axis=1),
                                                         channels(scale_features))), None)
            local_scores = local.correction(grid_calls, local_bank.valid, local.local_design(local_bank.variables),
                                            old_models["local"], local_width)
            inherited = base.confirm.demote(local_scores, empirical_veto(score_ecdf, own_core), original_width)
            fields = base.input_matrix(full_raw, local_bank, inherited, cut, core, median, spread)[:, 1:]
            with patch.multiple(parent.shared, NEW_FEATURES=parent.prior.FEATURES, measure=parent.prior.measurement):
                wave = parent.shared.read_observations(r, project, data, day, grid_calls)
            short_ok = np.isfinite(wave).all(axis=1)
            usable = old_ok | short_ok
            distances_summary = {str(w): dict(
                references_with_any_old_observation=int(len(np.unique(targets[old_ok & (distances <= w)]))),
                references_with_any_short_vh=int(len(np.unique(targets[short_ok & (distances <= w)]))),
                references_with_any_joint_observation=int(len(np.unique(targets[old_ok & short_ok & (distances <= w)]))),
                references_with_any_union=int(len(np.unique(targets[usable & (distances <= w)]))),
            ) for w in RADIUS}
            qualified = np.flatnonzero(usable & (distances <= RADIUS[0]))
            _, first = np.unique(targets[qualified], return_index=True)
            idx = qualified[first]
            assert len(np.unique(targets[idx])) == len(idx)
            margin = inherited[:, 0] - cut
            design = parent.features(margin, fields, wave[:, :5], old_ok, short_ok, "union_physical")
            assert np.isfinite(design[idx]).all()
            additions.append((day, design[idx], margin[idx], distances[idx]))
            receipt.update(physically_queried_cells=len(positions), coverage_by_distance=distances_summary,
                           final_new_training_negatives=len(idx), final_below_inherited_high=int((margin[idx] < 0).sum()),
                           observed_margin_range=([float(margin[idx].min()), float(margin[idx].max())] if len(idx) else None),
                           observed_distance_range_m=([float(distances[idx].min()), float(distances[idx].max())] if len(idx) else None))
        else:
            receipt.update(physically_queried_cells=0, final_new_training_negatives=0, final_below_inherited_high=0)
        coverage[day] = receipt
        print(day, receipt, flush=True)
    io.write(output/"intake.json", dict(early=coverage, source_roles="xView3 official confirmed nonship in training",
            late_reference_read=False, formal_confirmation_scored=False, primary_admission_distance_m=50.))
    return additions, train_raw_margin


def nearest_controls(new, new_margin, new_day, old, margin, old_day, labels):
    identified = np.flatnonzero(~labels)
    donors = []
    kinds = defaultdict(int)
    for x, score, day in zip(new, new_margin, new_day, strict=True):
        same_day = old_day[identified] == day
        same_support = (old[identified, 1:3] == x[1:3]).all(axis=1)
        priorities = 2*(~same_day).astype(int) + (~same_support)
        nearby = abs(margin[identified] - score)
        winner = np.lexsort((identified, nearby, priorities))[0]
        donors.append(identified[winner])
        kinds[("same_date_support", "only_same_date", "only_same_support", "global")[priorities[winner]]] += 1
    return np.asarray(donors), dict(kinds)


def fit(x, margin, labels, dates, new, new_margin, new_dates):
    donors, support = nearest_controls(new, new_margin, new_dates, x, margin, dates, labels)
    total = len(labels) + len(new)
    steps = ceil(parent.EXPOSURE * total / base.BATCH)
    z = torch.from_numpy(np.vstack((x, new)))
    offset = torch.as_tensor(np.r_[margin, new_margin], dtype=torch.float32)
    targets = torch.as_tensor(np.r_[labels, np.zeros(len(new), dtype=bool)], dtype=torch.float32)
    models = {arm: [] for arm in ARMS}
    samples = {}
    added_probability = len(new) / (int((~labels).sum()) + len(new))
    for seed in base.SEEDS:
        original = base.balanced_batches(labels, seed, steps, base.BATCH)
        slots = base.BATCH // 2
        rng = np.random.default_rng(np.random.SeedSequence([seed, 43303]))
        proposed = rng.integers(len(new), size=(steps, slots))
        use = rng.random((steps, slots)) < added_probability
        frequency, supplemented = original.copy(), original.copy()
        frequency[:, :slots][use] = donors[proposed[use]]
        supplemented[:, :slots][use] = len(labels) + proposed[use]
        arms = dict(zip(ARMS, (original, frequency, supplemented), strict=True))
        samples[str(seed)] = data = dict(
            replaced_nonship_slots=int(use.sum()), true_new_negatives_exposed=len(np.unique(proposed[use])),
            slots_for_each_new_reference_sorted=np.sort(np.bincount(proposed[use], minlength=len(new))).tolist(),
            input_opportunities_per_arm=original.size, last_loss={})
        for arm, rows in arms.items():
            assert (targets[rows[:, :slots]] == 0).all() and (targets[rows[:, slots:]] == 1).all()
            torch.manual_seed(seed)
            head = nn.Sequential(nn.Linear(z.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            optimizer = torch.optim.AdamW(head.parameters(), lr=base.LR, weight_decay=.01)
            cycle = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps-1, eta_min=base.LR*.01)
            for step, batch in enumerate(rows, start=1):
                optimizer.zero_grad(set_to_none=True)
                revised = offset[batch] + parent.WIDTH*torch.tanh(head(z[batch]).squeeze(1))
                loss = parent.point_loss(revised, offset[batch], targets[batch])
                loss.backward()
                optimizer.step()
                if step < steps:
                    cycle.step()
            assert torch.isfinite(loss)
            models[arm].append(head.eval())
            data["last_loss"][arm] = float(loss.detach())
            print(f"{arm} seed {seed}: {steps} updates", flush=True)
    return models, dict(
        old_fit_ships=int(labels.sum()), old_fit_explicit_nonships=int((~labels).sum()),
        added_true_explicit_nonships=len(new), parameters=sum(p.numel() for p in head.parameters()),
        batch_size=base.BATCH, new_negative_probability=added_probability, updates=steps,
        sample_slots=steps*base.BATCH, old_only_pool_exposure_rounds=steps*base.BATCH/len(labels),
        augmented_pool_exposure_rounds=steps*base.BATCH/total, paired_seeds=base.SEEDS,
        frequency_donor_matching=support, frequency_donor_score_gap_quantiles=np.quantile(
            abs(margin[donors]-new_margin), [0., .5, 1.]).tolist(), seed_metrics=samples)


class NoNewIdentity(Exception):
    pass


def run(project, data, output):
    training_sets = {}
    original = base.detector_inputs
    feature_original = parent.features
    model_arms = parent.FIT_ARMS
    labels_order = []
    label_prepare = base.prepare_training

    def track_prep(*args):
        outcome = label_prepare(*args)
        labels_order.append(outcome[2])
        return outcome

    def track(r, local, data, project, day, scope, raw, core, ordinary, inherited_width, local_width):
        result = original(r, local, data, project, day, scope, raw, core, ordinary, inherited_width, local_width)
        if scope == "train":
            training_sets[day] = (r, local, core, ordinary, inherited_width, local_width, result)
        return result

    def features(margin, old, short, old_ok, short_ok, arm):
        branch = arm if arm in model_arms else "union_physical"
        return feature_original(margin, old, short, old_ok, short_ok, branch)

    def training(designs, margin, labels, *, loss_fn=None):
        anchor_data, existing = feature_augmentation(training_sets, project, data, output)
        if not any(len(rows[1]) for rows in anchor_data):
            raise NoNewIdentity
        design = designs["union_physical"]
        for arm in ARMS:
            np.testing.assert_array_equal(design, designs[arm])
        raw_margin = np.concatenate([m for m, _, _ in existing])
        supported = np.concatenate([old | short for _, short, old in existing])
        day_names = tuple(training_sets)
        all_dates = np.concatenate([np.repeat(day, len(m)) for day, (m, _, _) in zip(day_names, existing, strict=True)])
        fit_idx = labels_order[0][supported[labels_order[0]]]
        np.testing.assert_array_equal(margin, raw_margin[fit_idx])
        new = np.vstack([a[1] for a in anchor_data])
        new_margin = np.concatenate([a[2] for a in anchor_data])
        new_days = np.concatenate([np.repeat(a[0], len(a[2])) for a in anchor_data])
        models, receipt = fit(design, margin, labels, all_dates[fit_idx], new, new_margin, new_days)
        return models, dict(receipt, early_intake_sha256=sha256((output/"intake.json").read_bytes()).hexdigest())

    gates = dict(parent.GATES)
    gates.update({arm: (arm, "union") for arm in ARMS[1:]})
    try:
        with patch.multiple(base, detector_inputs=track, prepare_training=track_prep):
            with patch.multiple(parent, FIT_ARMS=(*model_arms, *ARMS[1:]), GATES=gates,
                                features=features, fit=training):
                parent.run(project, data, output, objective="rescue_known_training_nonships",
                           protocol=HERE/"PROTOCOL_ZH.md", fit_arms=ARMS)
    except NoNewIdentity:
        print("No new primary training identities available, no fit or late scoring performed.", flush=True)
        return ("intake.json",)
    return FILES


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / f).exists() for f in FILES):
        raise FileExistsError("Preserve the completed rescue evidence.")
    parent.configure_cpu()
    with TemporaryDirectory(prefix="rescue_train_", dir=HERE) as scratch:
        dest = Path(scratch)
        names = run(args.project, args.data, dest)
        if args.verify:
            hashes = {}
            for name in names:
                payload = (dest/name).read_bytes()
                if payload != (HERE/name).read_bytes():
                    raise ValueError(f"Independent repeat disagrees in {name}")
                hashes[name] = sha256(payload).hexdigest()
            io.write(HERE/"verification.json", dict(byte_exact=hashes, formal_confirmation_scored=False))
        else:
            for name in names:
                (dest/name).replace(HERE/name)
