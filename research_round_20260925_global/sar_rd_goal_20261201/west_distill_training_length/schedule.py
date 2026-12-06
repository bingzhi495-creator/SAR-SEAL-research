"""Compare matched checkpoints from the existing RD distillation training."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


PREVIOUS = Path(__file__).resolve().parents[1] / "west_paired_identity_distill"
sys.path.insert(0, str(PREVIOUS))
import experiment
import student

CHECKPOINTS = (100, 160, 300, 500)


def fit_checkpoints(network, optimizer, evaluate_loss, checkpoints):
    saved, history = {}, []
    for step in range(1, max(checkpoints) + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = evaluate_loss()
        history.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
        if step in checkpoints:
            saved[step] = deepcopy(network).eval()
    return saved, history


def fit(data, project):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    by_day, features, classes, aux = {}, [], [], []
    for day in student.EARLY:
        calls, design = student.read_rd(data, day, "train")
        rows, roles, label_note = student.labelled(data, project, day, calls)
        chosen, target, sham, note = student.teacher_targets(data, day, calls, student.audit.ordinary)
        features.append(design)
        classes.append((design[rows], roles))
        aux.append((design[chosen], target, sham))
        by_day[day] = {"labels": label_note, "teacher": note}
    joined = np.concatenate(features)
    center, scale = joined.mean(0), np.maximum(joined.std(0), .1)

    def norm(raw):
        return torch.as_tensor(((raw - center) / scale).clip(-5, 5), dtype=torch.float32)

    x = norm(np.concatenate([part[0] for part in classes]))
    y = np.concatenate([part[1] for part in classes])
    truth = torch.tensor(y == 2, dtype=torch.float32)
    weight = torch.tensor(student.WEIGHTS[y] / np.bincount(y)[y], dtype=torch.float32)
    support = norm(np.concatenate([part[0] for part in aux]))
    aweight = torch.tensor(np.concatenate([np.full(len(part[0]), 1. / (len(aux) * len(part[0])))
                                           for part in aux]), dtype=torch.float32)
    targets = {key: torch.tensor(np.concatenate([part[index] for part in aux]), dtype=torch.float32)
               for key, index in (("paired_focus", 1), ("shuffled_focus", 2))}
    models = {k: {arm: [] for arm in student.ARMS} for k in CHECKPOINTS}
    reports = {k: {arm: {} for arm in student.ARMS} for k in CHECKPOINTS}
    for arm in student.ARMS:
        for seed in student.SEEDS:
            torch.manual_seed(seed)
            network = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 2))
            nn.init.zeros_(network[2].weight)
            nn.init.zeros_(network[2].bias)
            optimizer = torch.optim.AdamW(network.parameters(), lr=.01, weight_decay=.03)

            def objective():
                main = weight @ F.binary_cross_entropy_with_logits(network(x)[:, 0], truth, reduction="none")
                if arm == "labels":
                    return main
                residual = network(support)[:, 1] - targets[arm]
                return main + .2 * (aweight @ residual.square())

            saved, history = fit_checkpoints(network, optimizer, objective, CHECKPOINTS)
            assert np.isfinite(history).all()
            for step, head in saved.items():
                with torch.no_grad():
                    teacher_mse = float(np.average((head(support)[:, 1].numpy() -
                                                    targets["paired_focus"].numpy())**2,
                                                   weights=aweight.numpy()))
                models[step][arm].append(head)
                reports[step][arm][str(seed)] = dict(
                    initial=history[0], last=history[step - 1],
                    parameters=sum(parameter.numel() for parameter in head.parameters()),
                    observed_teacher_training_mse=teacher_mse)
    return {step: ((norm, models[step]), dict(dates=by_day, class_counts=np.bincount(y).tolist(),
                    steps=step, seeds=list(student.SEEDS), auxiliary_weight=.2, arms=reports[step]))
            for step in CHECKPOINTS}


def calibrate(data, project, trained, output):
    with TemporaryDirectory(prefix="west_rd_timeline_cal_") as cache:
        points = {}
        for step, state in trained.items():
            path = Path(cache) / f"{step}.json"
            experiment.calibrate(data, project, path, state)
            points[str(step)] = student.audit.read(path)
            print("July work points", step, flush=True)
    assert points["160"] == student.audit.read(PREVIOUS / "lock.json")
    experiment.save(output, dict(checkpoints=points, original_160_all_fields_exact=True,
                                 late_reference_opened=False, official_confirmation_scored=False))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replay(data, project, trained, lock, output):
    points = student.audit.read(lock)
    assert not points["late_reference_opened"] and points["original_160_all_fields_exact"]
    summary = {}
    with TemporaryDirectory(prefix="west_rd_timeline_replay_") as cache:
        for step, state in trained.items():
            key = str(step)
            restored, result = Path(cache) / f"{step}_lock.json", Path(cache) / f"{step}_result.json"
            experiment.save(restored, points["checkpoints"][key])
            experiment.run_replay(data, project, restored, result, state)
            replayed = student.audit.read(result)
            if step == 160:
                assert replayed == student.audit.read(PREVIOUS / "results.json")
            summary[key] = {scope: dict(area_km2=cases["area_km2"], known_ships=cases["known_ships"],
                                        budget=cases["budget"], methods=cases["methods"],
                                        paired_focus_same_known_ships_as=cases["paired_focus_same_known_ships_as"])
                            for scope, cases in replayed["scopes"].items()}
            print("Historical development replay", step, flush=True)
    experiment.save(output, dict(lock_digest=digest(lock), checkpoints=summary,
                                 original_160_all_fields_exact=True, historical_development=True,
                                 official_confirmation_scored=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "replay", "verify"))
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    lock, output = here / "lock.json", here / "results.json"
    trained = fit(args.data, args.project)
    if args.stage == "calibrate":
        calibrate(args.data, args.project, trained, lock)
    elif args.stage == "replay":
        replay(args.data, args.project, trained, lock, output)
    else:
        with TemporaryDirectory(prefix="west_rd_timeline_verify_") as cache:
            fresh_lock, fresh_output = Path(cache) / "lock.json", Path(cache) / "results.json"
            calibrate(args.data, args.project, trained, fresh_lock)
            assert fresh_lock.read_bytes() == lock.read_bytes()
            replay(args.data, args.project, trained, fresh_lock, fresh_output)
            assert fresh_output.read_bytes() == output.read_bytes()
        experiment.save(here / "verification.json", dict(byte_exact=True, lock_sha256=digest(lock),
                        results_sha256=digest(output), original_160_all_fields_exact=True,
                        official_confirmation_scored=False))


if __name__ == "__main__":
    main()
