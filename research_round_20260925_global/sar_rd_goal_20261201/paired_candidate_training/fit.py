"""Compare equal-budget paired-view training with same-acquisition mismatches."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "gfw_candidate_transfer"
sys.path.insert(0, str(SOURCE))
from source import Net, cut, metrics

EARLY = ("20200407", "20200421", "20200511", "20200514", "20200630")
CAL = "20200706"
DATES = ("20200719", "20200724", "20200824", "20200910")
MODES = ("focused_only", "rd_only", "focused_then_rd", "paired_soft", "shuffled_soft")
SEEDS = (11, 29, 47)


def load_data():
    rows = {}
    for day in EARLY + (CAL,) + DATES:
        with np.load(SOURCE / "private" / (day + ".npz"), allow_pickle=False) as d:
            rows[day] = {k: d[k] for k in ("focused", "rd", "y", "base")}
    train = {k: np.concatenate([rows[d][k] for d in EARLY]) for k in rows[EARLY[0]]}
    day_ids = np.concatenate([np.full(len(rows[d]["y"]), i) for i,d in enumerate(EARLY)])
    if (len(day_ids), train["y"].sum()) != (377, 208):
        raise ValueError("Published training event population changed")
    return train, day_ids, rows


def schedule(y, day_ids, seed):
    rng = np.random.default_rng(seed)
    ids = [np.flatnonzero(y == cls) for cls in (0, 1)]
    warmup = [(rng.permutation(np.r_[rng.choice(ids[0], 16), rng.choice(ids[1], 16)]),
               int(rng.integers(8))) for _ in range(96)]
    main = [(rng.integers(len(y), size=32), int(rng.integers(8))) for _ in range(96)]
    other = np.empty(len(y), dtype=int)
    for day in np.unique(day_ids):
        index = rng.permutation(np.flatnonzero(day_ids == day))
        if len(index) < 2:
            raise ValueError("Cannot form same-day mismatch")
        other[index] = np.roll(index, 1)
    assert np.all(other != np.arange(len(y))) and np.array_equal(day_ids, day_ids[other])
    return warmup, main, other


def view(data, ids, aug):
    a = np.rot90(data[ids], aug % 4, axes=(-2, -1))
    if aug >= 4:
        a = a[..., ::-1]
    return torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(1)


def optimizer(net):
    return torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)


def labeled(net, train, batches, domain):
    opt = optimizer(net)
    loss_log = []
    for ids, aug in batches:
        opt.zero_grad()
        logits = net(view(train[domain], ids, aug))
        loss = nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(train["y"][ids]).float())
        loss.backward()
        opt.step()
        loss_log.append(loss.item())
    return loss_log


def distill(net, teacher, train, batches, mapping):
    opt = optimizer(net)
    loss_log = []
    for ids, aug in batches:
        with torch.no_grad():
            target = torch.sigmoid(teacher(view(train["focused"], mapping[ids], aug)) / 2)
        opt.zero_grad()
        logits = net(view(train["rd"], ids, aug)) / 2
        loss = 4 * nn.functional.binary_cross_entropy_with_logits(logits, target)
        loss.backward()
        opt.step()
        loss_log.append(loss.item())
    return loss_log


def scores(net, rows):
    net.eval()
    with torch.inference_mode():
        return {domain: {day: np.concatenate([net(x).sigmoid().numpy() for x in
                     torch.from_numpy(rows[day][domain]).unsqueeze(1).split(128)])
                for day in (CAL, *DATES)} for domain in ("focused", "rd")}


def points(y, prediction, cutoff):
    base = metrics(y, prediction, cutoff)
    for key, threshold in (("calibrated", cutoff), ("fixed_half", .5)):
        calls = prediction >= threshold
        base[key] = dict(tp=int(np.sum(calls & (y == 1))), fp=int(np.sum(calls & (y == 0))),
                         fn=int(np.sum(~calls & (y == 1))), tn=int(np.sum(~calls & (y == 0))))
    return base


def evaluate(rows, output):
    cutoff = cut(rows[CAL]["y"], output["rd"][CAL])
    report = {}
    for domain, data in output.items():
        results = {d: points(rows[d]["y"], p, cutoff) for d,p in data.items()}
        results["later_three"] = points(np.concatenate([rows[d]["y"] for d in DATES[1:]]),
                                        np.concatenate([data[d] for d in DATES[1:]]), cutoff)
        report[domain] = results
    return report


def run():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train, day_ids, rows = load_data()
    cache = HERE / "private"
    cache.mkdir(exist_ok=True)
    outputs = {mode: [] for mode in MODES}
    result = {"independent_confirmation_scored": False, "seeds": {}, "mean_scores": {}}
    for seed in SEEDS:
        warmup, main, perm = schedule(train["y"], day_ids, seed)
        initial = {}
        losses = {}
        for domain in ("focused", "rd"):
            torch.manual_seed(seed)
            pre = Net()
            losses[domain] = labeled(pre, train, warmup, domain)
            initial[domain] = pre.eval()
        seed_rows = {}
        for mode in MODES:
            start = "rd" if mode == "rd_only" else "focused"
            net = Net()
            net.load_state_dict(initial[start].state_dict())
            if mode in ("paired_soft", "shuffled_soft"):
                mapping = perm if mode == "shuffled_soft" else np.arange(len(perm))
                log = distill(net, initial["focused"], train, main, mapping)
            else:
                log = labeled(net, train, main, "focused" if mode == "focused_only" else "rd")
            result_scores = scores(net, rows)
            outputs[mode].append(result_scores)
            seed_rows[mode] = dict(stage1_first_last=[np.mean(losses[start][:16]), np.mean(losses[start][-16:])],
                stage2_first_last=[np.mean(log[:16]), np.mean(log[-16:])], outcomes=evaluate(rows, result_scores))
            torch.save(net.state_dict(), cache / f"{mode}_{seed}.pt")
        result["seeds"][str(seed)] = seed_rows
        print("trained seed", seed, flush=True)
    baseline = {day: rows[day]["base"] for day in (CAL, *DATES)}
    result["original"] = evaluate(rows, {"rd":baseline})["rd"]
    result["advance_conditions"] = []
    for mode, members in outputs.items():
        avg = {domain: {d:np.mean([p[domain][d] for p in members], axis=0) for d in baseline}
               for domain in ("focused", "rd")}
        outcomes = evaluate(rows, avg)
        result["mean_scores"][mode] = outcomes
        rd = outcomes["rd"]
        if (min(rd[day]["auroc"] for day in DATES) > .60 and rd["later_three"]["auroc"] >= .75
                and rd["later_three"]["auroc"] > result["original"]["later_three"]["auroc"]):
            result["advance_conditions"].append(mode)
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    run()
