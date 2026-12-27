"""Four-light, specimen-level replay. Only the first image enters the controller."""
import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

import infer
from infer import ACTIONS, choose, controller_features, network, pair_inputs

SPLITS = ("train", "val", "test")


def load(root, folds):
    groups = {s: [] for s in SPLITS}
    names, seen = [], set()
    views, masks = [], []
    with (root / "splits.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name, split = row["id"], row["split"]
            if (not re.fullmatch(r"[\w-]+", name) or split not in SPLITS
                    or name.casefold() in {s.casefold() for s in names}):
                raise ValueError(f"Invalid or repeated ID/split: {row}")
            a = []
            for k in ["N", "E", "S", "W", "mask"]:
                path = root / name / (k + ".png")
                with Image.open(path) as im:
                    if im.mode != "L" or im.format != "PNG":
                        raise ValueError(f"Expected grayscale uint8 PNG: {path}")
                    a.append(np.array(im))
            block = np.stack(a)
            if min(block.shape[1:]) < 8 or (views and views[0].shape != block[:4].shape):
                raise ValueError("Use one registered H,W >= 8 for every specimen")
            if not set(np.unique(a[-1])).issubset({0, 1, 255}):
                raise ValueError(f"Not a binary mask: {name}")
            digest = hashlib.sha256(block[:4].tobytes()).digest()
            if digest in seen:
                raise ValueError(f"Duplicated four-image set: {name}")
            seen.add(digest)
            groups[split].append(len(names))
            names.append(name)
            views.append(block[:4])
            masks.append(block[4] > 0)
    groups = {s: np.array(g, dtype=int) for s, g in groups.items()}
    x = torch.from_numpy(np.stack(views)).float() / 255.0
    y = torch.from_numpy(np.stack(masks)).bool()
    pos = y.flatten(1).any(1).numpy()
    for s, ids in groups.items():
        if min(pos[ids].sum(), (~pos[ids]).sum()) < (folds if s == "train" else 1):
            raise ValueError(f"Need both labels per split and training fold: {s}")
    return x, y, pos, groups, names


def fit_controller(n, gains, positive):
    z = controller_features(n)
    mu, sd = z.mean(0), z.std(0).clip(min=1e-5)
    z = (z - mu) / sd
    weights = np.where(positive, 0.5 / positive.sum(), 0.5 / (~positive).sum())
    z = np.column_stack([z, np.ones(len(z))])
    penalty = np.diag([0.1] * (z.shape[1] - 1) + [0.0])
    w = np.linalg.solve(z.T @ (weights[:, None] * z) + penalty,
                        z.T @ (weights[:, None] * gains))
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist()}


def inputs(x, a):
    # a=0 gives the single-view control, a=1..3 selects E/S/W.
    n, other = x[:, 0], x[torch.arange(len(a)), a]
    return pair_inputs(n, other, a)


def fit(x, y, ids, args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = network().to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(args.epochs):
        order = rng.permutation(len(ids) * 4)
        for at in range(0, len(order), args.batch):
            j = order[at:at + args.batch]
            idx, a = ids[j // 4], torch.from_numpy(j % 4).long()
            logits = net(inputs(x[idx], a).to(args.device)).flatten(1)
            target = y[idx].flatten(1).float().to(args.device)
            p = logits.sigmoid()
            dice = (2 * (p * target).sum(1) + 1) / (p.sum(1) + target.sum(1) + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target, pos_weight=target.new_tensor(12.0)) + 1 - dice.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


@torch.inference_mode()
def replay(net, x, y, ids, args):
    rows = []
    for at in range(0, len(ids), args.batch):
        idx = ids[at:at + args.batch]
        t = y[idx].flatten(1)
        cols = []
        for a in range(4):
            b = inputs(x[idx], torch.full((len(idx),), a))
            pred = net(b.to(args.device)).cpu().flatten(1) >= 0
            size, real = pred.sum(1), t.sum(1)
            score = 2 * (pred & t).sum(1) / (size + real).clamp_min(1)
            cols.append(torch.where(real > 0, score, (size < args.min_pixels).float()))
        rows.append(torch.stack(cols, 1).numpy())
    return np.concatenate(rows).astype(float)


def summarize(scores, positive):
    dice = scores[positive].mean(axis=0)
    specificity = scores[~positive].mean(axis=0)
    return {"positive_dice": dice.tolist(), "clean_false_alarm_rate": (1 - specificity).tolist(),
            "balanced_utility": ((dice + specificity) / 2).tolist()}


def export_cpu(directory, net, params, hw, args):
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("Use a new or empty export directory")
    cfg = dict(params, format="light-v1", actions=ACTIONS, hw=list(hw),
               min_pixels=args.min_pixels, synthetic=args.smoke)
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, directory / "network.pt")
    (directory / "controller.json").write_text(json.dumps(cfg, allow_nan=False), encoding="utf-8")


@torch.inference_mode()
def verify_export(directory, root, model, x, ids, names, chosen):
    # Replay one specimen at a time using the exact disk/CPU inference path.
    cpu = infer.load_net(directory)
    flips, different = 0, 0
    for idx, expected in zip(ids, chosen):
        d = root / names[idx]
        cfg, first, a = infer.select(directory, d / "N.png")
        second = infer.read_frame(d / (ACTIONS[a][-1] + ".png"), ACTIONS[a][-1], cfg["hw"])
        pred = infer.predict(cpu, first, a, second)
        original = inputs(x[[idx]], torch.tensor([int(expected)]))
        ref = model(original.to(next(model.parameters()).device))[0, 0].cpu() >= 0
        flips += int(a != expected)
        different += int((ref != pred).sum())
    return {"specimens": len(ids), "pixels": int(x[ids, 0].numel()),
            "changed_lamps": flips, "changed_mask_pixels": different}


def experiment(root, args):
    x, y, pos, groups, names = load(root, args.folds)
    tr, va, te = (groups[k] for k in SPLITS)
    rng = np.random.default_rng(args.seed)
    held = [np.array_split(rng.permutation(tr[pos[tr] == v]), args.folds) for v in (True, False)]
    scores = np.full((len(x), 4), np.nan)
    for parts in zip(*held):
        oof = np.concatenate(parts)
        net = fit(x, y, np.setdiff1d(tr, oof), args)
        scores[oof] = replay(net, x, y, oof, args)
    assert np.isfinite(scores[tr]).all() and np.isnan(scores[np.r_[va, te]]).all()
    params = fit_controller(x[tr, 0], scores[tr, 1:] - scores[tr, :1], pos[tr])
    final = fit(x, y, tr, args)
    val = summarize(replay(final, x, y, va, args)[:, 1:], pos[va])
    fixed = int(np.argmax(val["balanced_utility"])) + 1
    chosen = choose(x[te, 0], params)
    test = replay(final, x, y, te, args)
    values = {"N": test[:, 0], "fixed": test[:, fixed], "random_expected": test[:, 1:].mean(1),
              "learned": test[np.arange(len(te)), chosen], "oracle": test[:, 1:].max(1)}
    check = None
    if args.export:
        export_cpu(args.export, final, params, x.shape[2:], args)
        if args.smoke:
            check = verify_export(args.export, root, final, x, te, names, chosen)
    return {"export_cpu_check": check, "synthetic": args.smoke, "seed": args.seed, "device": args.device,
            "torch": str(torch.__version__), "epochs": args.epochs, "folds": args.folds,
            "batch": args.batch, "min_pixels": args.min_pixels, "hw": list(x.shape[2:]),
            "split_counts_positive_clean": {s: [int(pos[g].sum()), int((~pos[g]).sum())]
                                             for s, g in groups.items()},
            "val_order": list(ACTIONS[1:]), "val": val, "fixed_pair": ACTIONS[fixed],
            "test": {k: summarize(v, pos[te]) for k, v in values.items()},
            "test_rows": [{"id": names[i], "positive": bool(pos[i]), "chosen": ACTIONS[chosen[j]],
                           "utility_by_action": dict(zip(ACTIONS, test[j].tolist()))}
                          for j, i in enumerate(te)]}


def synthetic(root, folds, seed):
    rng = np.random.default_rng(seed)
    with (root / "splits.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split"])
        for split, count in zip(SPLITS, [max(12, 2 * folds), 6, 6]):
            for i in range(count):
                name = split + str(i)
                writer.writerow([name, split])
                d = root / name
                d.mkdir()
                m = Image.new("L", (32, 32))
                mode = i // 2 % 3
                if i % 2:
                    h = int(rng.integers(6, 23))
                    ImageDraw.Draw(m).line([(3, h), (28, h + 7 * (mode - 1))], fill=255, width=2)
                m.save(d / "mask.png")
                for j, k in enumerate("NESW"):
                    img = rng.normal(85, 5, (32, 32)) + np.array(m) * (0.6 if j == mode + 1 else 0.1)
                    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(d / (k + ".png"))


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--data", type=Path)
    g.add_argument("--smoke", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seed", type=int, default=47)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--min-pixels", type=int, default=1)
    p.add_argument("--out", type=Path)
    p.add_argument("--export", type=Path, help="Write CPU weights and controller to a fresh directory")
    args = p.parse_args()
    if args.epochs is None:
        args.epochs = 14 if args.smoke else 30
    if args.folds < 2 or min(args.epochs, args.batch, args.min_pixels) < 1:
        p.error("Need folds>=2, epochs, batch and min-pixels>=1")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("Requested CUDA is unavailable")
    torch.set_num_threads(2)
    if args.smoke:
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            synthetic(Path(tmp), args.folds, args.seed)
            report = experiment(Path(tmp), args)
    else:
        report = experiment(args.data, args)
    body = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        args.out.write_text(body + "\n", encoding="utf-8")
    print(body)


if __name__ == "__main__":
    main()
