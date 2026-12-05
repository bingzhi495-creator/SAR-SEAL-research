"""Test a label-free score anchor for the joint West RD correction."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
PARENT_DIR = HERE.parent / "west_rd_signed_union"
spec = spec_from_file_location("signed_union_parent", PARENT_DIR / "study.py")
parent = module_from_spec(spec)
spec.loader.exec_module(parent)
base, io = parent.base, parent.shared
ARMS = ("union_physical", "known_shrink", "unknown_uniform", "unknown_stratified")
BIN_EDGES = (-2., -1., -.5, 0., .5, 1.)
NORMALIZER = .5
GUARD_M = 600.
FILES = ("intake.json", *parent.FILES)


def hash_array(array):
    return sha256(array.astype("<i8", copy=False).tobytes()).hexdigest()


def samples(strata, steps, seed):
    groups = np.unique(strata)
    pool_rng, bucket_rng = [np.random.default_rng(s) for s in np.random.SeedSequence([seed, 90351]).spawn(2)]
    slots = steps * base.BATCH
    uniform = pool_rng.integers(len(strata), size=(steps, base.BATCH))
    selected = np.resize(bucket_rng.permutation(groups), slots)
    bucket_rng.shuffle(selected)
    balanced = np.empty(slots, dtype=np.int64)
    for label in groups:
        mask = selected == label
        balanced[mask] = bucket_rng.choice(np.flatnonzero(strata == label), size=int(mask.sum()), replace=True)
    stratified = balanced.reshape(steps, base.BATCH)
    frequencies = np.array([int((selected == g).sum()) for g in groups])
    assert frequencies.max() - frequencies.min() <= 1
    return uniform, stratified


def check_samples():
    strata = np.repeat([1, 5, 7], [1, 4, 13])
    uni, balance = samples(strata, 9, 11)
    assert uni.shape == balance.shape == (9, base.BATCH)
    assert int((strata[balance] == 1).sum()) == 72
    assert 0 <= uni.min() <= uni.max() < len(strata)
    np.testing.assert_array_equal(balance, samples(strata, 9, 11)[1])


def describe_draws(indices, strata, names, margin):
    seen = np.unique(indices)
    rows = strata[indices]
    return dict(
        slots=indices.size, unique_candidates=len(seen), index_sha256=hash_array(indices),
        early_above_inherited_cut_slots=int((margin[indices] >= 0).sum()),
        slots_per_stratum={names[k]: int((rows == k).sum()) for k in np.unique(strata)},
    )


def fit(design, margin, labels, unknown, unknown_margin, strata, names):
    steps = ceil(parent.EXPOSURE * len(labels) / base.BATCH)
    x = torch.from_numpy(design)
    unseen = torch.from_numpy(unknown)
    offsets = torch.as_tensor(margin, dtype=torch.float32)
    target = torch.as_tensor(labels, dtype=torch.float32)
    models = {arm: [] for arm in ARMS}
    seed_receipt = {}
    for seed in base.SEEDS:
        rows = base.balanced_batches(labels, seed, steps, base.BATCH)
        plain, balanced = samples(strata, steps, seed)
        flat = rows.ravel()
        seed_log = dict(
            updates=steps, labeled_slots=steps*base.BATCH, positive_slots=int(labels[flat].sum()),
            explicit_nonship_slots=int((~labels[flat]).sum()), labels_sha256=hash_array(rows),
            unknown_uniform=describe_draws(plain, strata, names, unknown_margin),
            unknown_stratified=describe_draws(balanced, strata, names, unknown_margin),
            fitting={},
        )
        for arm in ARMS:
            torch.manual_seed(seed)
            head = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            signature = sha256(b"".join(p.detach().numpy().astype("<f4", copy=False).tobytes()
                                        for p in head.parameters())).hexdigest()
            assert seed_log.setdefault("initial_parameters_sha256", signature) == signature
            opt = torch.optim.AdamW(head.parameters(), lr=base.LR, weight_decay=.01)
            cycle = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps-1, eta_min=base.LR*.01)
            anchored = balanced if arm == "unknown_stratified" else plain
            for step, (known, u) in enumerate(zip(rows, anchored, strict=True), 1):
                opt.zero_grad(set_to_none=True)
                edit = parent.WIDTH * torch.tanh(head(x[known]).squeeze(1))
                base_loss = parent.point_loss(offsets[known] + edit, offsets[known], target[known])
                if arm in ("unknown_uniform", "unknown_stratified"):
                    with_anchor = parent.WIDTH * torch.tanh(head(unseen[u]).squeeze(1))
                    penalty = with_anchor.square().mean()
                else:
                    with torch.no_grad():
                        with_anchor = parent.WIDTH * torch.tanh(head(unseen[u]).squeeze(1))
                    penalty = edit.square().mean()
                loss = base_loss if arm == "union_physical" else base_loss + NORMALIZER * penalty
                loss.backward()
                opt.step()
                if step < steps:
                    cycle.step()
            assert torch.isfinite(loss)
            models[arm].append(head.eval())
            seed_log["fitting"][arm] = dict(last_loss=float(loss.detach()),
                                             last_bce=float(base_loss.detach()),
                                             last_residual_square=float(penalty.detach()),
                                             arms_same_labeled_batch=True)
            print(f"{arm}, seed {seed}: completed {steps} paired updates.", flush=True)
        seed_receipt[str(seed)] = seed_log

    return models, dict(
        seed_receipt=seed_receipt, fit_ships=int(labels.sum()), fit_explicit_nonships=int((~labels).sum()),
        control_for_extra_forward=True, actual_labeled_equivalent_exposures=steps*base.BATCH/len(labels),
        labeled_batch=base.BATCH, anchor_batch=base.BATCH, updates=steps,
        penalty_weight=NORMALIZER, score_edit_width=parent.WIDTH, score_margin_bin_edges=BIN_EDGES,
        parameters=sum(p.numel() for p in head.parameters()), final_lr=opt.param_groups[0]["lr"],
    )


def reference_record(calls, events, roles, admitted, grid, student):
    coords = student.sphere(calls, grid)
    dist, ids = cKDTree(events).query(coords, k=2)
    unique = (dist[:, 0] <= 200.) & (dist[:, 1] > 200) & admitted[ids[:, 0]]
    separation, _ = cKDTree(events[admitted]).query(coords)
    return dict(distance_to_training_reference=separation, unique=unique, refs=ids[:, 0],
                event_roles=roles, train_admitted=admitted)


def inventory(day, geo, labels, support, margin):
    roles, refs = geo["event_roles"], geo["refs"]
    belongs = geo["unique"]
    before = np.zeros(len(support), dtype=bool)
    before[labels] = True
    known_nonship = refs[before & support & (roles[refs] == 1)]
    known_ships = refs[before & support & (roles[refs] == 2)]
    anchors = support & (geo["distance_to_training_reference"] > GUARD_M)
    assert np.all(belongs[labels]) and np.all(~anchors[labels])
    receipt = dict(
        day=day, candidate_count=len(support), supported_union=int(support.sum()),
        eligible_unknown=int(anchors.sum()), unknown_above_high=int((anchors & (margin >= 0)).sum()),
        minimum_unknown_distance_to_train_reference_m=float(geo["distance_to_training_reference"][anchors].min()),
    )
    for name, positive, known in (("ship", 2, known_ships), ("explicit_nonship", 1, known_nonship)):
        mask = (roles[refs] == positive) & belongs
        reference_with_supported = np.unique(refs[mask & support])
        below_refs = np.unique(refs[mask & support & (margin < 0)])
        new_novel = np.setdiff1d(below_refs, known)
        receipt[name] = dict(
            official_training_references=int((geo["train_admitted"] & (roles == positive)).sum()),
            references_with_unique_candidate=int(len(np.unique(refs[mask]))),
            references_with_supported_unique_candidate=int(len(reference_with_supported)),
            previous_selected_with_support=len(known), previous_selected_below_high=int((before & mask & support & (margin < 0)).sum()),
            supported_reference_with_any_below_high=len(below_refs),
            new_below_high_reference_not_already_in_supported_fit=len(new_novel),
            rows_below_high_for_already_supervised_identity=int((mask & ~before & support & (margin < 0)
                                                                 & np.isin(refs, known)).sum()),
        )
    return anchors, receipt


def run(project, data, output):
    check_samples()
    collect = {}
    prepare_base, base_features = base.prepare_training, parent.features
    legacy_arms = parent.FIT_ARMS

    def prepare(r, project, data):
        import student

        ready = prepare_base(r, project, data)
        core, raw_days, rows, _, _ = ready
        offsets = 0
        for day, raw in raw_days:
            measured = core.condition["load_matrix"](r.engine, data, project, day, "train")
            assert len(measured.calls) == len(raw)
            grid, events, roles, admitted = student.product_truth(data, project, day)
            record = reference_record(measured.calls, events, roles, admitted, grid, student)
            use = (rows >= offsets) & (rows < offsets + len(raw))
            collect[day] = (record, rows[use] - offsets)
            offsets += len(raw)
        collect["all_train_rows"] = rows
        return ready

    feature_batches = []

    def entered(margin, old, short, old_ok, short_ok, arm):
        use_arm = arm if arm in legacy_arms else "union_physical"
        matrix = base_features(margin, old, short, old_ok, short_ok, use_arm)
        if arm == "union_physical" and len(feature_batches) < len(collect) - 1:
            flag = 2*old_ok.astype(int) + short_ok
            feature_batches.append((matrix, margin, flag))
        return matrix

    def training(matrices, margin, labels, *, loss_fn=None):
        day_names = tuple(d for d in collect if d != "all_train_rows")
        assert len(day_names) == len(feature_batches) == 2
        receipts, features, margins, groups, names = {}, [], [], [], {}
        offset_id = 0
        for day, (design, old_margin, flag) in zip(day_names, feature_batches, strict=True):
            record, label_idx = collect[day]
            assert len(design) == len(record["refs"])
            keep, report = inventory(day, record, label_idx, flag > 0, old_margin)
            receipts[day] = report
            codes = np.digitize(old_margin[keep], BIN_EDGES) * 4 + flag[keep]
            for code in np.unique(codes):
                names[int(code + offset_id)] = f"{day}_margin_bin{code//4}_availability{code%4}"
            features.append(design[keep])
            margins.append(old_margin[keep])
            groups.append(codes + offset_id)
            offset_id += (len(BIN_EDGES)+1)*4
        note = dict(early=receipts, guard_m=GUARD_M, reference_unique_m=200,
                    heldout_calibration_labels_used_for_anchor_sampling=False,
                    artificial_nonships_used=False, formal_confirmation_scored=False)
        io.write(output / "intake.json", note)
        print(f"Verified below-cutoff IDs and admission: {note}", flush=True)
        if any(r["explicit_nonship"]["new_below_high_reference_not_already_in_supported_fit"]
               for r in receipts.values()):
            raise ValueError("New confirmed below-cutoff nonship references must be considered first.")
        original = matrices["union_physical"]
        for value in matrices.values():
            np.testing.assert_array_equal(value, original)
        support = np.concatenate([flag > 0 for _, _, flag in feature_batches])
        fit_rows = collect["all_train_rows"][support[collect["all_train_rows"]]]
        np.testing.assert_array_equal(np.vstack([made for made, _, _ in feature_batches])[fit_rows], original)
        models, detail = fit(original, margin, labels, np.vstack(features),
                             np.concatenate(margins), np.concatenate(groups), names)
        return models, dict(detail, intake_sha256=sha256((output/"intake.json").read_bytes()).hexdigest())

    branches = dict(parent.GATES)
    branches.update({arm: (arm, "union") for arm in ARMS[1:]})
    with patch.object(base, "prepare_training", prepare):
        with patch.multiple(parent, FIT_ARMS=(*legacy_arms, *ARMS[1:]), GATES=branches, features=entered, fit=training):
            parent.run(project, data, output, objective="point_bce_and_score_anchors",
                       protocol=HERE/"PROTOCOL_ZH.md", fit_arms=ARMS)

    historical = base.read(PARENT_DIR/"results.json")["report"]
    current = base.read(output/"results.json")["report"]
    for arm in ("baseline", "union_physical", "union_weights_common_gate", "union_weights_short_gate"):
        if current[arm] != historical[arm]:
            raise ValueError(f"Prior signed-head control did not reproduce: {arm}")
    lock = base.read(output/"lock.json")["training"]
    predecessor = base.read(PARENT_DIR/"lock.json")["training"]
    for seed, record in lock["seed_receipt"].items():
        assert record["labels_sha256"] == predecessor["exposure"][seed]["batch_indices_sha256"]
        assert record["initial_parameters_sha256"] == predecessor["initial_parameters_sha256"][seed]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify and any((HERE / name).exists() for name in FILES):
        raise FileExistsError("Keep published score-anchor outputs intact.")
    parent.configure_cpu()
    with TemporaryDirectory(prefix="west_unlabeled_anchor_", dir=HERE) as scratch:
        directory = Path(scratch)
        run(args.project, args.data, directory)
        if args.verify:
            hashes = {}
            for name in FILES:
                payload = (directory/name).read_bytes()
                if payload != (HERE/name).read_bytes():
                    raise ValueError(f"Independent replay differs in {name}")
                hashes[name] = sha256(payload).hexdigest()
            io.write(HERE/"verification.json", dict(byte_exact=hashes, predecessor_baseline_reproduced=True,
                                                     formal_confirmation_scored=False))
        else:
            for name in FILES:
                (directory/name).replace(HERE/name)
