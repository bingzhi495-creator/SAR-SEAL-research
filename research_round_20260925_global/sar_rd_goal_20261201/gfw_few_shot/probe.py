"""Paired small-data RD probes with pretrained or randomly initialized frozen features."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

OUT = Path(__file__).resolve().parent
STUDY = OUT.parent
PRIOR = STUDY / "gfw_candidate_transfer"
PRIVATE = OUT / "private"
sys.path.insert(0, str(PRIOR))
from source import Net, cut, metrics

EARLY = ("20200407", "20200421", "20200511", "20200514", "20200630")
CAL = "20200706"
LATER = ("20200719", "20200724", "20200824", "20200910")
DAYS = EARLY + (CAL, ) + LATER
SEEDS = (11, 29, 47)
BUDGETS = (1, 2, 5)
FAMILIES = ("pretrained", "random")


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def read_data():
    rows = {}
    for day in DAYS:
        with np.load(PRIOR / "private" / (day + ".npz"), allow_pickle=False) as d:
            rows[day] = {k: d[k] for k in ("rd", "base", "y")}
    return rows


@torch.inference_mode()
def features(data, family, seed):
    torch.manual_seed(seed)
    net = Net()
    if family == "pretrained":
        net.load_state_dict(
            torch.load(PRIOR / "private/model.pt", map_location="cpu", weights_only=True))
    extractor = net.encoder[:-3].eval()
    output = {}
    for day, rows in data.items():
        images = rows["rd"]
        views = []
        for augment in range(8 if day in EARLY else 1):
            image = np.rot90(images, augment % 4, axes=(-2, -1))
            if augment >= 4:
                image = image[..., ::-1]
            batches = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(1).split(128)
            views.append(np.concatenate([extractor(batch).numpy() for batch in batches]))
        output[day] = np.stack(views, axis=1)
        assert output[day].shape == (len(images), len(views), 512)
    return output


def schedule(y, seed):
    rng = np.random.default_rng(seed)
    choices = [np.flatnonzero(y == cls) for cls in (0, 1)]
    if not all(len(c) for c in choices):
        return None
    steps = []
    for _ in range(96):
        selected = rng.permutation(np.concatenate([rng.choice(c, 16) for c in choices]))
        steps.append((selected, rng.integers(0, 8, size=32)))
    return steps


def train(data, matrix, budget, seed, steps):
    train_days = EARLY[:budget]
    x = np.concatenate([matrix[day] for day in train_days])
    y = np.concatenate([data[day]["y"] for day in train_days])
    mean = x.mean(axis=(0, 1))
    std = np.maximum(x.std(axis=(0, 1)), 1e-4)
    x = torch.from_numpy((x - mean) / std)
    labels = torch.from_numpy(y).float()
    probe = nn.Linear(512, 1)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=.005, weight_decay=.01)
    lossfn = nn.BCEWithLogitsLoss()
    loss_log = []
    for ids, aug in steps:
        optimizer.zero_grad()
        loss = lossfn(probe(x[ids, aug]).flatten(), labels[ids])
        loss.backward()
        optimizer.step()
        loss_log.append(loss.item())
    scores = {}
    for day in (CAL, *LATER):
        feats = torch.from_numpy((matrix[day][:, 0, :] - mean) / std)
        with torch.inference_mode():
            scores[day] = torch.sigmoid(probe(feats).flatten()).numpy()
    model = {
        "seed": seed,
        "mean": torch.tensor(mean),
        "std": torch.tensor(std),
        "probe": probe.state_dict()
    }
    return scores, model, {
        "updates": len(steps),
        "fitted_parameters": 513,
        "first_16_mean_bce": float(np.mean(loss_log[:16])),
        "last_16_mean_bce": float(np.mean(loss_log[-16:]))
    }


def evaluate(scores, data):
    threshold = cut(data[CAL]["y"], scores[CAL])
    result = {day: metrics(data[day]["y"], v, threshold) for day, v in scores.items()}
    result["later_three"] = metrics(np.concatenate([data[day]["y"] for day in LATER[1:]]),
                                    np.concatenate([scores[day] for day in LATER[1:]]), threshold)
    return result


def main():
    PRIVATE.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    data = read_data()
    base = {day: data[day]["base"] for day in (CAL, *LATER)}
    reference = {
        "original": evaluate(base, data),
        "constant": evaluate({
            day: np.ones(len(s)) * .5
            for day, s in base.items()
        }, data)
    }
    previous = json.loads((PRIOR / "target.json").read_text(encoding="utf8"))
    for day, v in reference["original"].items():
        assert v == previous["results"][day]["original"]["july06_cut"]
    reference["zero_shot"] = {
        d: previous["results"][d]["rd"]["july06_cut"]
        for d in reference["original"]
    }
    counts = {}
    schedules = {}
    for budget in BUDGETS:
        y = np.concatenate([data[d]["y"] for d in EARLY[:budget]])
        counts[budget] = {
            "dates": EARLY[:budget],
            "ship": int(y.sum()),
            "nonship": int(len(y) - y.sum())
        }
        for seed in SEEDS:
            schedules[budget, seed] = schedule(y, seed)
    assert [(x["ship"], x["nonship"]) for x in counts.values()] == [(78, 67), (90, 69), (208, 169)]
    pooled = {b: {k: [] for k in FAMILIES} for b in BUDGETS}
    report = {b: {k: {} for k in FAMILIES} for b in BUDGETS}
    external = features(data, "pretrained", SEEDS[0])
    for seed in SEEDS:
        random = features(data, "random", seed)
        for family, matrix in zip(FAMILIES, (external, random)):
            for budget in BUDGETS:
                result, state, fit = train(data, matrix, budget, seed, schedules[budget, seed])
                pooled[budget][family].append(result)
                report[budget][family][seed] = {"results": evaluate(result, data), "fit": fit}
                torch.save(state, PRIVATE / f"{family}_{budget}_{seed}.pt")
    ensembles = {}
    for budget, candidates in pooled.items():
        ensembles[budget] = {}
        for family, seeds in candidates.items():
            scores = {day: np.mean([r[day] for r in seeds], axis=0) for day in base}
            ensembles[budget][family] = evaluate(scores, data)
            np.savez_compressed(PRIVATE / f"ensemble_{family}_{budget}.npz", **scores)
    differences = {}
    for budget, by_family in report.items():
        differences[budget] = {}
        for day in (*LATER, "later_three"):
            differences[budget][day] = {}
            for metric in ("auroc", "ap", "balanced_accuracy"):
                deltas = [
                    by_family["pretrained"][s]["results"][day][metric] -
                    by_family["random"][s]["results"][day][metric] for s in SEEDS
                ]
                differences[budget][day][metric] = {
                    "paired_seed_deltas": deltas,
                    "mean": float(np.mean(deltas))
                }
    primary = ensembles[5]
    gate = all(primary["pretrained"][day]["auroc"] >= .60 and primary["pretrained"][day]["auroc"] > max(
        primary["random"][day]["auroc"], reference["original"][day]["auroc"])
               for day in (LATER[0], "later_three"))
    save(
        OUT / "results.json", {
            "counts": counts,
            "seeds": SEEDS,
            "seed_results": report,
            "mean_probability": ensembles,
            "paired_differences": differences,
            "references": reference,
            "advance_to_full_rerank": gate
        })


if __name__ == "__main__":
    main()
