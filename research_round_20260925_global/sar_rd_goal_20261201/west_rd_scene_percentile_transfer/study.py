"""Run small matched ranking heads with label-free scene score normalization."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from normalization import apply, reference


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SEEDS = (11, 29, 47)
BATCH = 24
WIDTH = .25
HEADS = {
    "robust_range": ("actual_range_mode", "robust", False),
    "source_range": ("actual_range_mode", "cdf", False),
    "scene_range": ("actual_range_mode", "cdf", True),
    "scene_hann": ("common_hann", "cdf", True),
    "scene_phase": ("second_half_phase_control", "cdf", True),
}
CALIBRATE = ("cal_recall80", "cal_strict")


def selected_rows(frame):
    assigned, ship = set(), []
    for i in np.argsort(-frame.raw[:, 0], kind="stable"):
        match = next((int(j) for j in frame.edges[i] if int(j) not in assigned), None)
        if match is not None:
            assigned.add(match)
            ship.append(i)
    others = np.flatnonzero(frame.labels == "explicit_nonship")
    if not len(ship) or not len(others):
        raise ValueError("A calibration fold has no reliable matched-label comparison")
    return np.array(ship, dtype=int), others


def make_head(columns):
    return nn.Sequential(nn.Linear(columns, 12), nn.Tanh(), nn.Linear(12, 1))


def fit_fold(frame):
    ship, nonship = selected_rows(frame)
    subject_count = len(ship) + len(nonship)
    updates = ceil(300 * subject_count / BATCH)
    base = torch.from_numpy(frame.inherited.astype(np.float32))
    variants = list(dict.fromkeys((axis, kind) for axis, kind, _ in HEADS.values()))
    trained, receipt = {}, {}
    for axis, kind in variants:
        data, groups = frame.features[axis], frame.groups[axis]
        anchors = reference(data, groups)
        features = torch.from_numpy(apply(data, groups, anchors, kind=kind))
        models, loss_record, initial = [], [], []
        for seed in SEEDS:
            batches = np.random.default_rng(seed + 1904)
            positives = batches.choice(ship, size=(updates, BATCH // 2), replace=True)
            negatives = batches.choice(nonship, size=(updates, BATCH // 2), replace=True)
            torch.manual_seed(seed)
            head = make_head(features.shape[1])
            initial.append(sha256(b"".join(w.detach().numpy().tobytes() for w in head.parameters())).hexdigest())
            optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates, eta_min=.00003)
            for positive, negative in zip(positives, negatives, strict=True):
                rows = np.concatenate((positive, negative))
                shift = WIDTH * torch.tanh(head(features[rows]).squeeze(1))
                ranking = base[rows] + shift
                p, n = ranking.chunk(2)
                loss = F.softplus(n - p).mean() + .02 * shift.square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                schedule.step()
            models.append(head.eval())
            loss_record.append(float(loss.detach()))
        trained[axis, kind] = (anchors, models)
        receipt[f"{axis}_{kind}"] = dict(initial_sha256=initial, last_losses=loss_record,
                                        parameters=sum(w.numel() for w in head.parameters()))
    if len({tuple(value["initial_sha256"]) for value in receipt.values()}) != 1:
        raise ValueError("Unmatched starting weights")
    return trained, dict(known_positive=len(ship), explicit_nonship=len(nonship),
                         updates=updates, steps_times_batch=updates * BATCH,
                         equivalent_epochs=updates * BATCH / subject_count,
                         seeds=SEEDS, batch=BATCH, branches=receipt)


@torch.inference_mode()
def score(frame, key, models, scene_bank=None):
    axis, kind, adapt = HEADS[key]
    old_bank, heads = models[axis, kind]
    anchors = scene_bank if adapt else old_bank
    x = torch.from_numpy(apply(frame.features[axis], frame.groups[axis], anchors, kind=kind))
    return WIDTH * torch.stack([torch.tanh(head(x).squeeze(1)) for head in heads]).mean(0).numpy()


def predictions(previous, engine, frames, fits, *, early):
    values = {"inherited": {date: frame.inherited for date, frame in frames.items()}}
    for arm, (axis, _, adapt) in HEADS.items():
        selected = {}
        for date, frame in frames.items():
            scene = reference(frame.features[axis], frame.groups[axis]) if adapt else None
            readouts = [score(frame, arm, bank, scene) for fitting_date, bank in fits.items()
                        if fitting_date != date or not early]
            shift = np.mean(np.vstack(readouts), axis=0)
            selected[date] = frame.inherited + shift
        values[arm] = selected
    return {arm: previous.rank(engine, frames, row) for arm, row in values.items()}


def run(project, data, output):
    source_path = PUBLIC / "west_range_mode_locked_envelope/study.py"
    with patch.object(sys, "path", [str(source_path.parent), *sys.path]):
        module = spec_from_file_location("prior_envelope_capture", source_path)
        prior = module_from_spec(module)
        sys.modules[module.name] = prior
        module.loader.exec_module(prior)
    with patch.object(sys, "path", [str(prior.SHARED), *sys.path]):
        common = prior.load("prior_pair_capacity", prior.SHARED / "study.py")
    gate = prior.read(PUBLIC / "west_chart_nonship_linkage/lock.json")["original_thresholds"]["cal_recall80"]
    lock = output / "scene_percentile_lock.json"
    early, engine = prior.collect(common, project, data, output, prior.EARLY, lock, gate)
    api = engine.earlier_score
    n, area = engine.EXPECTED_TRAIN_AND_LOCK
    fits, recipes = {}, {}
    for day, frame in early.items():
        fits[day], recipes[day] = fit_fold(frame)
        print("Actual fold", day, {k: v for k, v in recipes[day].items() if k != "branches"}, flush=True)
    ranking = predictions(prior, engine, early, fits, early=True)
    decisions = {}
    for name, table in ranking.items():
        summary = api.summarize(table, n, area)
        cuts = {cut: summary[cut] for cut in CALIBRATE}
        decisions[name] = dict(cuts=cuts, early=prior.snapshot_points(api, table, n, area, cuts))
        print("Early", name, {k: (p["tp"], p["fp"]) if p else None
                              for k, p in decisions[name]["early"].items()}, flush=True)
    prior.write(lock, dict(decisions=decisions, fitted=recipes, width=WIDTH, early_references=n, early_area_km2=area,
                           protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                           normalization_uses_target_identity=False, late_reference_read_before_lock=False,
                           formal_confirmation_scored=False))
    print("Scene-percentile early workpoints locked before late source access.", flush=True)

    late, engine = prior.collect(common, project, data, output, prior.LATE, lock, gate)
    area, n = engine.SCOPES["full"]
    if n != 165 or sum(len(frame.raw) for frame in late.values()) != 30606:
        raise ValueError("Late historical assessment scope changed")
    api = engine.earlier_score
    ranks = predictions(prior, engine, late, fits, early=False)
    rows = {}
    for arm, rank in ranks.items():
        cuts = decisions[arm]["cuts"]
        target = prior.prefix_target(rank, ceil(.8 * n))
        limits = api.summarize(rank, n, area)
        frozen = prior.snapshot_points(api, rank, n, area, cuts)
        actual = api.snapshot(rank, target, n, area)
        tail = api.snapshot(rank, limits["area_precision90"], n, area)
        rows[arm] = dict(frozen=frozen, same132=actual, retrospective_joint=tail)
        print("Late", arm, {k: (p["tp"], p["fp"]) if p else None for k, p in frozen.items()},
              "same132", actual["fp"] if actual else None, "joint", tail["tp"] if tail else None, flush=True)
    prior.write(output / "results.json", dict(results=rows, n_ships=n, area_km2=area, maximum_extra=int(area // 1000),
                                             ordinary_replay_only=True, formal_confirmation_scored=False,
                                             lock_sha256=sha256(lock.read_bytes()).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    names = ("scene_percentile_lock.json", "results.json")
    if any((HERE / name).exists() != args.verify for name in names):
        raise ValueError("Use --verify after the first recorded execution")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory(prefix="west_scene_percentiles_", dir=args.data) as scratch:
        work = Path(scratch)
        run(args.project, args.data, work)
        hashes = {}
        for name in names:
            result = (work / name).read_bytes()
            if args.verify:
                if (HERE / name).read_bytes() != result:
                    raise ValueError(f"Independent replay differs in {name}")
                hashes[name] = sha256(result).hexdigest()
            else:
                with (HERE / name).open("xb") as file:
                    file.write(result)
        if args.verify:
            import json
            (HERE / "verification.json").write_text(json.dumps(dict(byte_exact=hashes, formal_confirmation_scored=False),
                                                               indent=2, sort_keys=True) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
