"""COCO RF-DETR Seg Nano to HRSID JPG boxes, with DINO subcell residuals.

The only allowed splits are the 3090 training images and 552 validation images.
Import RFDetector(checkpoint) to run one uint8 grayscale image in memory.
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("RFDETR_TELEMETRY_ENABLED", "false")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import argparse
from collections import defaultdict
from dataclasses import replace
from importlib.metadata import version
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F
from rfdetr.config import RFDETRSegNanoConfig
from rfdetr.models._defaults import MODEL_DEFAULTS
from rfdetr.models.lwdetr import build_model_from_config

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rfdetr_prompt_20261222"))
from data import Archive, digest, NAMES, read, roster, TRAIN

COCO = "a44613a4ecd6b5ba61a62002c600b0b6cb7a9da2936a45317ec4b62c635fb99b"
URL = "https://repo.roboflow.com/rfdetr/rf-detr-seg-n-ft.pth"
QUERIES = 164


def configure(seed):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cv2.setNumThreads(1)
    # Keep room for the CUDA context and library workspaces outside the allocator.
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(7600 * 2**20 / total, 0)


def base_model(groups, init=None):
    cfg = RFDETRSegNanoConfig(pretrain_weights=None, group_detr=groups, num_classes=1,
                              num_queries=QUERIES, segmentation_head=False)
    net = build_model_from_config(cfg, defaults=replace(MODEL_DEFAULTS, force_no_pretrain=True))
    if init is not None:
        if digest(init) != COCO:
            raise ValueError("Expected the original COCO rf-detr-seg-nano.pt")
        orig = torch.load(init, map_location="cpu", weights_only=True)["model"]
        active = net.state_dict()
        for name, param in active.items():
            if name == "_kp_active_mask":
                assert not param.numel()
                continue
            value = orig[name]
            if "class_embed" in name:
                # COCO category 9 (boat) becomes ship slot 0, unused row 0 becomes slot 1.
                value = value[[9, 0]]
            elif name in ("query_feat.weight", "refpoint_embed.weight"):
                # Keep the first 100 rows of each query group. Extra rows from
                # another COCO group retain distinct, pretrained query features.
                v = value.reshape(13, 100, -1)
                value = torch.cat([v[:groups], v[groups:2*groups, :QUERIES-100]], 1).reshape_as(param)
            assert value.shape == param.shape, name
            active[name] = value
        net.load_state_dict(active, strict=True)
    return net


class SARCells(nn.Module):
    """Preserve 3 x 3 relative positions and bright peaks within each DINO patch."""
    def __init__(self):
        super().__init__()
        self.mix = nn.Sequential(nn.Conv2d(36, 32, 1, bias=False), nn.GroupNorm(4, 32), nn.SiLU())
        self.down = nn.Conv2d(384, 32, 1)
        self.context = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, groups=4, bias=False),
                                     nn.GroupNorm(4, 32), nn.SiLU(), nn.ChannelShuffle(4))
        self.write = nn.Conv2d(32, 384, 1, bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self, x, gray):
        # A 4 x 4 subcell stores both its mean and strongest return. Normalize
        # log contrast against 7 x 7 subcells and measure directional continuity.
        avg = F.avg_pool2d(gray, 4, 4)
        peak = F.max_pool2d(gray, 4, 4)
        z = torch.log1p(8 * avg)
        pool = lambda t: F.avg_pool2d(t, 7, 1, 3, count_include_pad=False)
        mu = pool(z)
        c = ((z - mu) * torch.rsqrt((pool(z*z) - mu*mu).clamp_min(0) + .04)).tanh()
        h = F.avg_pool2d(c, (1, 5), 1, (0, 2), count_include_pad=False)
        v = F.avg_pool2d(c, (5, 1), 1, (2, 0), count_include_pad=False)
        cues = F.pixel_unshuffle(torch.cat([c, peak-avg, h-c, v-c], 1), 3)
        patch = x[:, 1:]
        b, _, side, _ = cues.shape
        feats = F.layer_norm(patch, (384,)).transpose(1, 2).reshape(b, 384, side, side)
        mixed = self.down(feats) + self.mix(cues)
        residual = self.write(self.context(mixed)).flatten(2).transpose(1, 2).tanh()
        scale = patch.detach().std(-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        out = patch + .2 * scale * residual
        return torch.cat([x[:, :1], out], 1)


class ShipRF(nn.Module):
    def __init__(self, groups, init=None):
        super().__init__()
        self.net = base_model(groups, init)
        self.cells = SARCells()
        dino = self.net.backbone[0].encoder.encoder
        assert dino.config.num_windows == 1 and dino.config.num_register_tokens == 0
        dino.encoder.layer[5].register_forward_hook(self.inject)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def inject(self, module, inputs, output):
        return (self.cells(output[0], self.gray),) + output[1:]

    def forward(self, x):
        self.gray = x
        return self.net((x - self.mean) / self.std)


def xyxy(x):
    c, wh = x[..., :2], x[..., 2:] * .5
    return torch.cat((c-wh, c+wh), -1)


def giou(a, b):
    def area(d):
        return d[..., 0] * d[..., 1]
    al, ah = a[..., :2], a[..., 2:]
    bl, bh = b[..., :2], b[..., 2:]
    overlap = area((ah.minimum(bh) - al.maximum(bl)).clamp_min(0))
    union = area(ah-al) + area(bh-bl) - overlap
    hull = area(ah.maximum(bh) - al.minimum(bl))
    iou = overlap / union.clamp_min(1e-10)
    return iou - 1 + union / hull.clamp_min(1e-10), iou


def objective(raw, labels, groups):
    """Independent bipartite matches per decoder layer and proposal group."""
    layers = [raw["enc_outputs"], *raw["aux_outputs"], raw]
    batch = len(labels)
    n = len(layers) * batch * groups
    x = torch.stack([r["pred_boxes"] for r in layers]).float().view(n, QUERIES, 4)
    logit = torch.stack([r["pred_logits"] for r in layers]).float().view(n, QUERIES, 2)
    sizes = [len(y) for y in labels]
    gt = np.zeros((batch, max(sizes), 4), dtype="f")
    for i, y in enumerate(labels):
        gt[i, :len(y)] = y
    t = torch.from_numpy(gt).cuda(non_blocking=True)
    with torch.no_grad():
        target = t[None, :, None].expand(len(layers), batch, groups, -1, -1).reshape(n, -1, 4)
        score = logit[..., 0:1]
        p = score.sigmoid()
        cls = .25 * (1-p).square() * F.softplus(-score) - .75 * p.square() * F.softplus(score)
        g, _ = giou(xyxy(x)[:, :, None], xyxy(target)[:, None])
        cost = 5 * torch.cdist(x, target, p=1) - 2 * g + 2 * cls
        arr = cost.cpu().numpy()
        # One host transfer for all assignment matrices, one for indices.
        indices = np.empty((n, max(sizes)), dtype=np.int64)
        indices.fill(-1)
        for i, c in enumerate(arr):
            m = sizes[(i // groups) % batch]
            src, tgt = linear_sum_assignment(c[:, :m])
            indices[i, tgt] = src
        row, col = np.where(indices >= 0)
        rows, ids, cols = torch.from_numpy(np.stack([row, indices[row, col], col])).cuda().unbind(0)
    src, dst = x[rows, ids], target[rows, cols]
    matched_g, iou = giou(xyxy(src), xyxy(dst))
    l1 = (src-dst).abs().sum(-1)
    prob = logit.sigmoid()
    y = (prob[rows, ids, 0].detach().pow(.25) * iou.detach().clamp_min(0).pow(.75)).clamp(.01, 1)
    pos = torch.zeros_like(logit)
    neg = prob.square()
    pos[rows, ids, 0] = y
    neg[rows, ids, 0] = 1-y
    ce = neg * F.softplus(logit) + pos * F.softplus(-logit)
    total = (5*l1.sum() + 2*(1-matched_g).sum() + 2*ce.sum()) / len(row)
    return total, iou[-sum(sizes)*groups:].detach().mean()


def load_data(root, names_dir, split):
    if split not in ("train", "val"):
        raise ValueError("Only train and val are allowed")
    files = roster(root, names_dir, split)
    labels = defaultdict(list)
    for r in read(root / "annotations/train2017.json")["annotations"]:
        if r["image_id"] in files:
            assert r["category_id"] == 1 and not r["iscrowd"]
            x, y, w, h = r["bbox"]
            assert min(w, h) > 0 and 0 <= x <= 800-w and 0 <= y <= 800-h
            labels[r["image_id"]].append([x, y, x+w, y+h])
    assert sum(map(len, labels.values())) == {"train":9135, "val":1912}[split]
    assert min(map(len, labels.values())) and len(files) == len(labels)
    images = np.empty((len(files), 800, 800), dtype="u1")
    db = Archive(root)
    try:
        for i, name in enumerate(files.values()):
            images[i] = db.image(name)
    finally:
        db.close()
    return list(files), images, [np.asarray(labels[i], dtype="f") for i in files]


def sample(rng, images, boxes, ids, side):
    batch = np.empty((len(ids), side, side), dtype="u1")
    labels = []
    for j, i in enumerate(ids):
        gray, b = images[i], boxes[i].copy()
        if rng.random() < .52:
            span = int(rng.integers(400, 800))
            xy = b[rng.integers(len(b))].reshape(2, 2).mean(0)
            start = np.clip(xy - span*rng.uniform(.15, .85, 2), 0, 800-span).astype(int)
            left, top = start
            gray = gray[top:top+span, left:left+span]
            b -= np.tile(start, 2)
            b = b.clip(0, span)
            b = b[np.all(b[:, 2:] > b[:, :2], 1)]
        size = len(gray)
        b /= size
        rot = int(rng.integers(4))
        gray = np.rot90(gray, rot)
        for _ in range(rot):
            b = np.stack([b[:, 1], 1-b[:, 2], b[:, 3], 1-b[:, 0]], 1)
        if rng.random() < .5:
            gray = gray[:, ::-1]
            b[:, [0, 2]] = 1-b[:, [2, 0]]
        batch[j] = cv2.resize(gray, (side, side), interpolation=cv2.INTER_LINEAR)
        centers = .5 * (b[:, :2] + b[:, 2:])
        labels.append(np.concatenate((centers, b[:, 2:]-b[:, :2]), 1))
    x = torch.from_numpy(batch).cuda(non_blocking=True)[:, None].float() / 255
    gain = torch.rand(len(ids), 1, 1, 1, device="cuda") * .34 + .83
    bias = torch.rand_like(gain) * .08 - .04
    return (x * gain + bias).clamp(0, 1), labels


def train(a):
    configure(a.seed)
    start = time.perf_counter()
    a.work.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    net = ShipRF(a.groups, a.work / "rf-detr-seg-nano.pt").cuda().train()
    print("initialized", torch.cuda.get_device_name(0), flush=True)
    params = defaultdict(list)
    for k, v in net.named_parameters():
        key = "cells" if k.startswith("cells.") else "encoder" if k.startswith("net.backbone.0.encoder.") else "detector"
        if v.requires_grad:
            params[key].append(v)
    rates = dict(cells=5e-4, encoder=3.5e-5, detector=1.6e-4)
    opt = torch.optim.AdamW([dict(params=params[k], lr=lr, peak=lr) for k, lr in rates.items()],
                            weight_decay=1e-4, fused=True)
    weights = [p.detach() for p in net.parameters()]
    shadow = [p.clone() for p in weights]
    _, images, boxes = load_data(a.root, a.names, "train")
    count = len(images)
    steps = 0
    per_epoch = math.ceil(count / a.batch)
    limit = a.epochs * per_epoch
    baseline = time.perf_counter()
    report = dict(initialization=URL, weights_sha256=COCO, seed=a.seed, train_images=count, train_instances=9135,
                  annotations_sha256=TRAIN, train_split_sha256=NAMES["train"], architecture="RF-DETR Seg Nano boxes + SARCells block 6",
                  trainable={k: sum(p.numel() for p in v) for k,v in params.items()}, queries=QUERIES, group_detr=a.groups,
                  rates=rates, batch=a.batch, sizes=a.sizes, requested_epochs=a.epochs, budget_minutes=a.minutes,
                  precision="bf16 mixed", rfdetr=version("rfdetr"), torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(0), train_history=[])
    print("training", report, flush=True)
    for epoch in range(a.epochs):
        epoch_start = time.perf_counter()
        order = rng.permutation(count)
        stats = []
        for ix in range(0, count, a.batch):
            ids = order[ix:ix+a.batch]
            side = int(rng.choice(a.sizes)) if steps else max(a.sizes)
            x, gt = sample(rng, images, boxes, ids, side)
            warm = min(200, max(1, limit // 15))
            progress = (steps + 1) / limit
            factor = min(1., (steps+1)/warm) * (.10 + .90 * math.cos(.5*math.pi*max(0., (progress-.58)/.42))**2)
            for g in opt.param_groups:
                g["lr"] = g["peak"] * factor
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                raw = net(x)
            loss, match_iou = objective(raw, gt, a.groups)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), .2, foreach=True, error_if_nonfinite=True)
            if steps == 0:
                for key, p in params.items():
                    assert any(v.grad is not None and v.grad.norm() > 0 for v in reversed(p)), key
            opt.step()
            steps += 1
            decay = .997 * (1 - math.exp(-steps / 500))
            torch._foreach_lerp_(shadow, weights, 1-decay)
            stats.append(torch.stack([loss.detach(), match_iou, grad]))
            if steps in (1, 10, 50) or steps % 100 == 0:
                summary = torch.stack(stats[-50:]).mean(0).tolist()
                print(steps, "/", limit, "sec", round(time.perf_counter()-baseline,1), "loss,iou,grad", summary,
                      "peak_reserved_MiB", int(torch.cuda.max_memory_reserved()/2**20), flush=True)
            if steps == 50:
                # Estimate the number of full passes that fit the wall-clock allowance.
                cost = (time.perf_counter()-baseline) / steps
                passes = max(1, int((a.minutes*60-(baseline-start)) / (per_epoch * cost)))
                limit = min(limit, passes * per_epoch)
        elapsed = time.perf_counter() - start
        train_seconds = time.perf_counter() - epoch_start
        means = torch.stack(stats).mean(0).tolist()
        report["train_history"].append(dict(epoch=epoch+1, steps=steps, seconds=train_seconds, loss=means[0],
                                           matched_iou=means[1], grad_norm=means[2], end_lr_factor=factor))
        report.update(epochs=epoch+1, steps=steps, seconds=elapsed,
                      peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        print("epoch", epoch+1, report["train_history"][-1], flush=True)
        remaining = a.minutes*60 - elapsed
        if epoch == 0:
            limit = per_epoch * min(a.epochs, 1 + max(0, int(remaining / train_seconds)))
        elif epoch < 4:
            limit = per_epoch * min(a.epochs, epoch + 1 + max(0, int(remaining / train_seconds)))
        finished = steps >= limit or remaining < train_seconds * .95
        if (epoch+1) % 4 == 0 or finished or epoch == 0:
            state = dict(net.state_dict())
            state.update({name: v for (name, _), v in zip(net.named_parameters(), shadow, strict=True)})
            tmp = a.work / "ema.tmp"
            torch.save(dict(model=state, groups=a.groups, steps=steps), tmp)
            tmp.replace(a.work / "ema.pt")
            report["ema_sha256"] = digest(a.work / "ema.pt")
            (a.work / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        if finished:
            break


def parse():
    p = argparse.ArgumentParser()
    for k in ("root", "names", "work"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--seed", type=int, default=7231)
    p.add_argument("--groups", type=int, default=3, choices=range(1,7))
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--minutes", type=float, default=42.)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--sizes", type=int, nargs="+", default=[432,480,528])
    return p.parse_args()


if __name__ == "__main__":
    train(parse())
