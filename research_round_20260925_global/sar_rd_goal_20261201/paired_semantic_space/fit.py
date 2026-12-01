"""Learn shared event embeddings, isolating same-object and same-class pair information."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SAR_RD_RESEARCH_ROOT", HERE.parent))
TRAIN = ("20200407", "20200421", "20200511", "20200514", "20200630")
CHECK = ("20200706", "20200719", "20200724", "20200824", "20200910")
ARMS = ("focused_only", "paired", "same_class_shuffle", "date_shuffle")
SEEDS = (11, 29, 47)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def windows(day):
    with np.load(ROOT / "gfw_candidate_transfer/private" / (day + ".npz")) as z:
        return {key: z[key] for key in ("focused", "rd", "y")}


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Conv2d(1, 12, 5, padding=2), nn.GroupNorm(3, 12), nn.SiLU(), nn.AvgPool2d(2),
            nn.Conv2d(12, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(512, 24))
        self.classifier = nn.Linear(24, 1)

    def forward(self, x):
        features = self.embed(x)
        return self.classifier(features).flatten(), F.normalize(features, dim=1)


def schedule(y, days, seed):
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == label) for label in (0, 1)]
    batches = [(rng.permutation(np.concatenate([rng.choice(pool, 16, replace=False) for pool in by_class])),
                int(rng.integers(8))) for _ in range(128)]
    valid = np.array([np.count_nonzero((days == d) & (y == v)) >= 2 for d, v in zip(days, y)])
    index = np.arange(len(y))
    maps = {"paired": index}
    for arm in ("same_class_shuffle", "date_shuffle"):
        mapping = index.copy()
        code = days * 2 + y if arm == "same_class_shuffle" else days
        for group in np.unique(code[valid]):
            members = rng.permutation(index[valid & (code == group)])
            mapping[members] = np.roll(members, 1)
        assert np.all(index[valid] != mapping[valid]) and np.array_equal(code, code[mapping])
        assert np.array_equal(np.sort(mapping[valid]), index[valid])
        maps[arm] = mapping
    assert valid.sum() == 376
    assert np.unique(np.concatenate([i for i, _ in batches])).size == 377
    return batches, valid, maps


def augment(x, ids, aug):
    batch = torch.rot90(x[ids], aug % 4, (-2, -1))
    return batch.flip((-1,)) if aug >= 4 else batch


def train(tensors, y, seed, arm, batches, valid, maps, cache):
    torch.manual_seed(seed)
    model = Encoder()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    losses = []
    for ids, aug in batches:
        opt.zero_grad()
        logits, f = model(augment(tensors["focused"], ids, aug))
        cls = F.binary_cross_entropy_with_logits(logits, y[ids])
        align = torch.zeros(())
        if arm != "focused_only":
            ok = valid[ids]
            _, r = model(augment(tensors["rd"], maps[arm][ids[ok]], aug))
            sim = f[ok] @ r.T / .15
            target = torch.arange(len(r))
            align = (F.cross_entropy(sim, target) + F.cross_entropy(sim.T, target)) / 2
        (cls + .25 * align).backward()
        opt.step()
        losses.append((cls.item(), align.item()))
    torch.save(model.state_dict(), cache / f"{arm}_{seed}.pt")
    return model.eval(), dict(first16=np.mean(losses[:16], axis=0).tolist(), last16=np.mean(losses[-16:], axis=0).tolist())


@torch.inference_mode()
def encode(model, data):
    if not len(data):
        return np.empty(0, dtype="f4"), np.empty((0, 24), dtype="f4")
    pairs = [model(batch) for batch in torch.from_numpy(data).unsqueeze(1).split(256)]
    logits, features = zip(*pairs)
    return torch.cat(logits).sigmoid().numpy(), torch.cat(features).numpy()


def retrieve(sim, labels, same_class):
    ids = np.arange(len(labels))
    allowed = labels[:, None] == labels[None, :] if same_class else np.ones_like(sim, dtype=bool)
    # A singleton is reported for classification, but it cannot test retrieval.
    take = allowed.sum(1) >= 2
    s = np.where(allowed, sim, -np.inf)
    target = s[ids, ids][:, None]
    greater = (s > target).sum(1)
    equal = (s == target).sum(1)
    hit = (greater == 0) / equal
    return dict(queries=int(take.sum()), top1=float(np.mean(hit[take])),
                chance=float(np.mean(1 / allowed.sum(1)[take])),
                median_rank=float(np.median(1 + greater[take] + (equal[take]-1)/2)))


def assess(y, scores):
    return dict(ships=int(y.sum()), nonships=int((y == 0).sum()),
                auc=float(roc_auc_score(y, scores)), ap=float(average_precision_score(y, scores)))


def main(data):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cache = data / HERE.name
    cache.mkdir(exist_ok=True)
    source = [windows(d) for d in TRAIN]
    y = np.concatenate([v["y"] for v in source]).astype("i8")
    days = np.repeat(np.arange(len(TRAIN)), [len(v["y"]) for v in source])
    assert len(y) == 377 and y.sum() == 208
    tensors = {k: torch.from_numpy(np.concatenate([v[k] for v in source])).unsqueeze(1) for k in ("focused", "rd")}
    test = {d: windows(d) for d in CHECK}
    per_seed = {}
    scores = {a: {d: [] for d in CHECK} for a in ARMS}
    for seed in SEEDS:
        batches, ok, maps = schedule(y, days, seed)
        per_seed[seed] = {}
        for arm in ARMS:
            model, loss = train(tensors, torch.from_numpy(y).float(), seed, arm, batches, ok, maps, cache)
            table = {}
            for day, arr in test.items():
                probs, rd = encode(model, arr["rd"])
                _, foc = encode(model, arr["focused"])
                sim = rd @ foc.T
                scores[arm][day].append(probs)
                table[day] = dict(classification=assess(arr["y"], probs), all=retrieve(sim, arr["y"], False),
                                  within_class=retrieve(sim, arr["y"], True))
            flip = None if arm == "focused_only" else int(np.sum(y[ok] != y[maps[arm][ok]]))
            per_seed[seed][arm] = dict(rd_partner_class_mismatches=flip, losses=loss, by_day=table)
            print(seed, arm, flush=True)
    ensemble = {}
    for arm in ARMS:
        means = {d: np.mean(scores[arm][d], axis=0) for d in CHECK}
        late = CHECK[-3:]
        ensemble[arm] = {d: assess(test[d]["y"], vals) for d, vals in means.items()}
        ensemble[arm]["later_three"] = assess(np.concatenate([test[d]["y"] for d in late]), np.concatenate([means[d] for d in late]))
    save(HERE / "window_results.json", dict(source_ships=208, source_nonships=169, eligible_pairs=376,
         architecture_parameters=sum(x.numel() for x in Encoder().parameters()), seeds=per_seed, ensemble=ensemble))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    main(p.parse_args().data)
