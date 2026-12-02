"""Train the same compact RD detector with three forms of supervision."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

from teacher import teacher_targets

PUBLIC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PUBLIC / "west_object_identity_factorization"))
from inputs import EARLY, audit, product_truth, sphere
from study import original

ARMS = ("labels", "paired_focus", "shuffled_focus")
SEEDS = (71, 137, 223)
STEPS = 160
WEIGHTS = np.array([.2, .4, .4])


def read_rd(data, day, scope):
    source = audit.ordinary(data / "rd_masked_patch_rank" / f"{day}_patches.npz")
    with np.load(source, allow_pickle=False) as a:
        calls, patches, mask = (a[f"{scope}_{k}"] for k in ("calls", "patches", "mask"))
    if scope != "train":
        np.testing.assert_array_equal(calls, original(data, day, scope))
    assert patches.shape == (len(calls), 2, 5, 5)
    assert mask.shape == (len(calls), 5, 5) and mask.dtype == bool and mask[:, 2, 2].all()
    assert (patches * ~mask[:, None] == 0).all() and np.isfinite(patches).all()
    design = np.column_stack([calls[:, 0], patches.reshape(len(calls), -1), mask.reshape(len(calls), -1)])
    return calls, design.astype("f4")


def labelled(data, project, day, calls):
    grid, events, label, admitted = product_truth(data, project, day)
    distance, nearest = cKDTree(events).query(sphere(calls, grid), k=2)
    unique = (distance[:, 0] <= 200) & (distance[:, 1] > 200)
    mapped = {}
    for row in np.flatnonzero(unique):
        j = nearest[row, 0]
        if admitted[j] and label[j] > 0:
            mapped.setdefault(j, row)
    known = np.array(list(mapped.values()))
    cells = calls[:, 1:].astype(int) // 512
    eligible = distance[:, 0] > 600.
    weak = []
    for (r, c), count in sorted(Counter(map(tuple, cells[known])).items()):
        pool = np.flatnonzero(eligible & np.all(cells == [r, c], axis=1))
        rng = np.random.default_rng(np.random.SeedSequence([30533, int(day), int(r), int(c)]))
        weak.extend(rng.choice(pool, min(count, len(pool)), replace=False))
    rows = np.r_[known, np.asarray(weak, int)]
    roles = np.r_[label[np.array(list(mapped))], np.zeros(len(weak), int)]
    assert len(rows) == len(np.unique(rows)) and set(roles) == {0, 1, 2}
    return rows, roles, dict(candidates=len(calls), label_counts=np.bincount(roles).tolist(),
                             weak_minimum_distance_m=float(distance[weak, 0].min()), grid=grid.verification)


def fit(data, project):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    by_day, features, classes, aux = {}, [], [], []
    for day in EARLY:
        calls, design = read_rd(data, day, "train")
        rows, roles, label_note = labelled(data, project, day, calls)
        chosen, target, sham, teacher_note = teacher_targets(data, day, calls, audit.ordinary)
        assert len(chosen) > 500
        features.append(design)
        classes.append((design[rows], roles))
        aux.append((design[chosen], target, sham))
        by_day[day] = {"labels": label_note, "teacher": teacher_note}
    joined = np.concatenate(features)
    center, scale = joined.mean(0), np.maximum(joined.std(0), .1)

    def norm(raw):
        return torch.as_tensor(((raw - center) / scale).clip(-5, 5), dtype=torch.float32)

    x = norm(np.concatenate([v[0] for v in classes]))
    y = np.concatenate([v[1] for v in classes])
    truth = torch.tensor(y == 2, dtype=torch.float32)
    weight = torch.tensor(WEIGHTS[y] / np.bincount(y)[y], dtype=torch.float32)
    support = norm(np.concatenate([v[0] for v in aux]))
    aweight = torch.tensor(np.concatenate([np.full(len(v[0]), 1. / (len(aux) * len(v[0]))) for v in aux]),
                           dtype=torch.float32)
    targets = {k: torch.tensor(np.concatenate([v[i] for v in aux]), dtype=torch.float32)
               for k, i in (("paired_focus", 1), ("shuffled_focus", 2))}
    models, report = {}, {}
    for arm in ARMS:
        arms, statistics = [], {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            network = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, 2))
            nn.init.zeros_(network[2].weight)
            nn.init.zeros_(network[2].bias)
            optim = torch.optim.AdamW(network.parameters(), lr=.01, weight_decay=.03)
            history = []
            for _ in range(STEPS):
                optim.zero_grad(set_to_none=True)
                classes_out = network(x)[:, 0]
                loss = weight @ F.binary_cross_entropy_with_logits(classes_out, truth, reduction="none")
                if arm != "labels":
                    auxiliary = network(support)[:, 1] - targets[arm]
                    loss = loss + .2 * (aweight @ auxiliary.square())
                history.append(float(loss.detach()))
                loss.backward()
                optim.step()
            network.eval()
            with torch.no_grad():
                correct = network(support)[:, 1].numpy()
                error = float(np.average((correct - targets["paired_focus"].numpy())**2, weights=aweight.numpy()))
            assert np.isfinite(history).all() and history[-1] < history[0]
            statistics[str(seed)] = dict(initial=history[0], last=history[-1],
                                         parameters=sum(v.numel() for v in network.parameters()),
                                         observed_teacher_training_mse=error)
            arms.append(network)
        models[arm], report[arm] = arms, statistics
    return (norm, models), dict(dates=by_day, class_counts=np.bincount(y).tolist(), steps=STEPS,
                                seeds=list(SEEDS), auxiliary_weight=.2, arms=report)


@torch.no_grad()
def predict(model, calls, rd_only_design):
    norm, models = model
    features = norm(rd_only_design)
    out = {"original": calls}
    for arm, heads in models.items():
        p = torch.stack([head(features)[:, 0].sigmoid() for head in heads]).mean(0).numpy()
        values = calls.copy()
        values[:, 0] -= .5 * (1. - p)
        assert np.all(values[:, 0] <= calls[:, 0]) and np.isfinite(values).all()
        out[arm] = values
    return out
