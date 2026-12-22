"""Paired guidance experiment on the ScaleNet detector.

Precedent: DACF-Net (https://doi.org/10.1080/17538947.2026.2696657).
See https://github.com/yang199809/DACF-Net/blob/main/mmdet/models/necks/msagfpn.py
CLFIM in that implementation fuses C4 and C5 and derives separate spatial-channel
modulators for C3 and C2 before a top-down pyramid. This experiment instead uses
one bounded, grouped directional gate before ScaleNet's scale competition. It
keeps the original center detector, with no proposal network or cascade. No
external model code or learned weights from DACF-Net are used.

high and local share all parameters, kernels and grid sizes. Their difference
tests the source of context (C4/C5 vs C2/C3) including its receptive field and
gradient routing. It cannot identify a causal effect of directionality alone.
The standalone training loop follows det_experiment.py for matched budgets.

fit and val take --root HRSID_JPG --work PRIVATE_WORK --out RUN_DIR
--init RESNET50 --seed 8201 --steps 10500 --batch 8 --variant high|local.
The fit task needs the existing read-only cnn/train cache. The val task
uses only the existing JPG validation roster and image members. A run is
complete only when the train.json or infer.json receipt has been written.
"""
import argparse
import copy
import math
import os
from pathlib import Path
import sys
import time

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "sar_design_20261222"
sys.path.insert(0, str(PREVIOUS))
import scale_net as old
import det_cnn as detector
import det_cnn_predict as inference
from det_cnn_data import TRAIN, NAMES, names, Archive, read, digest, save
from phase import RESNET

SIDE = 384
SIZES = (800, 1024, 1280, 640)
VARIANTS = ("high", "local")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def source_hashes():
    return {p.name: digest(p) for p in [
        Path(__file__), Path(old.__file__), Path(detector.__file__), Path(inference.__file__),
        PREVIOUS/"crops.py", PREVIOUS/"det_cnn_data.py", PREVIOUS/"phase.py", PREVIOUS.parent/"rfdetr_prompt_20261222"/"data.py",
    ]}


class DirectionGate(nn.Module):
    """Guide 24 groups of four channels in each of the first two laterals."""
    def __init__(self):
        super().__init__()
        self.reduce = detector.conv(192, 48, 1)
        self.across = nn.Conv2d(48, 48, (1, 9), padding=(0, 4), groups=48, bias=False)
        self.along = nn.Conv2d(48, 48, (9, 1), padding=(4, 0), groups=48, bias=False)
        self.surround = nn.Conv2d(48, 48, 3, dilation=2, padding=2, groups=48, bias=False)
        self.mix = nn.Sequential(nn.BatchNorm2d(48), nn.SiLU(), nn.Conv2d(48, 48, 1, bias=False))
        # Start with exactly the unmodified ScaleNet, including the scale competition.
        nn.init.zeros_(self.mix[-1].weight)

    def forward(self, first, second):
        # Pool both aligned laterals to stride 8 in each arm. Identical computation.
        context = torch.cat([F.avg_pool2d(a, 2) for a in (first, second)], 1)
        z = self.reduce(context)
        z = z + self.across(z) + self.along(z) + self.surround(z)
        delta = .5 * torch.tanh(self.mix(z))
        return F.interpolate(delta, size=first.shape[-2:], mode="bilinear",
                             align_corners=False).chunk(2, dim=1)


class GuidedScaleNet(old.ScaleNet):
    """The single intervention is the source of guidance, after common grid alignment."""
    def __init__(self, variant, init):
        super().__init__(init)
        self.variant = variant
        self.guide = DirectionGate()

    def guide_laterals(self, levels):
        start = 2 if self.variant == "high" else 0
        gains = self.guide(levels[start], levels[start + 1])
        low = []
        for feature, change in zip(levels[:2], gains):
            grouped = feature.unflatten(1, (24, 4))
            low.append(feature + (grouped * change.unsqueeze(2)).flatten(1, 2))
        return low + levels[2:]

    def forward(self, x):
        # Keep the same intensity stream, encoder and scale alignment as ScaleNet.
        intensity = torch.log1p(8*x)
        a = F.avg_pool2d(intensity, (1, 9), 1, (0, 4), count_include_pad=False)
        b = F.avg_pool2d(intensity, (9, 1), 1, (4, 0), count_include_pad=False)
        bright = F.avg_pool2d(torch.sigmoid(2*(intensity-1)), 3, 1, 1)
        channels = torch.cat([x, intensity, intensity-a, intensity-b, bright, (a-b).abs()], 1)
        texture = self.texture(channels.contiguous(memory_format=torch.channels_last))
        grey = torch.cat(((x-.485)/.229, (x-.456)/.224, (x-.406)/.225), 1)
        e = self.enc
        y = e.maxpool(e.relu(e.bn1(e.conv1(grey.contiguous(memory_format=torch.channels_last)))))
        levels = []
        for block, lateral in zip([e.layer1, e.layer2, e.layer3, e.layer4], self.lat):
            y = block(y)
            z = lateral(y)
            if z.shape[-2:] != texture.shape[-2:]:
                z = F.interpolate(z, size=texture.shape[-2:], mode="bilinear", align_corners=False)
            levels.append(z)
        levels = self.guide_laterals(levels)
        bids = torch.cat([offer(z) for offer, z in zip(self.offer, levels)], 1)
        coeff = (bids + self.local(texture)).softmax(1)
        mixed = sum(z * (.8*coeff[:, j:j+1] + .05) for j, z in enumerate(levels))
        merged = self.merge(torch.cat([texture, mixed], 1))
        fg = self.fill(merged)
        aligned = self.align(torch.cat((merged, fg.sigmoid()), 1))
        return self.centers(aligned), self.bounds(aligned), F.pixel_shuffle(fg, 2)


def build(variant, init=None):
    require(variant in VARIANTS, "Unknown semantic guidance variant")
    return GuidedScaleNet(variant, init)


def load(folder):
    """Return a verified CPU evaluation model from a completed training branch."""
    folder = Path(folder)
    info = read(folder/"train.json")
    require(info["train_names"] == NAMES["train"] and info["init"] == RESNET, "Training identity")
    require(info["source"] == info["sources"]["semantic.py"] and info["grid"]=="mask", "Wrong run")
    require(info["sources"] == source_hashes(), "Training and inference programs differ")
    path = folder/"ema.pt"
    require(info["sha256"] == digest(path), "Unexpected EMA file")
    model = build(info["variant"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def params(net):
    return sum(p.numel() for p in net.parameters())


def fit(args):
    require(args.init is not None and digest(args.init) == RESNET, "Expected ImageNet ResNet-50")
    require(args.batch > 0 and args.steps > 0, "Nonpositive budget")
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    require(not any((folder/f).exists() for f in ("ema.pt", "train.json", "multi.json", "infer.json")),
            "Use a fresh branch directory")
    start = time.perf_counter()
    sources = source_hashes()
    torch.manual_seed(args.seed)
    # This process owns its sampler configuration. No prior source is changed.
    detector.SIDE = SIDE
    detector.N = SIDE // detector.S
    root = args.work/"cnn"/"train"
    cache_digest = digest(root/"train.json")
    sampler = detector.Sampler(root)
    sampler.rng = np.random.default_rng(args.seed)
    require(sampler.meta["source"] == TRAIN and len(sampler.objects) == 9127, "Wrong chip cache")
    model = build(args.variant, args.init).to(device="cuda", memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    groups = [{"params": model.enc.parameters()},
              {"params": [p for n,p in model.named_parameters() if not n.startswith("enc.")]}]
    optimizer = torch.optim.AdamW(groups, lr=.0015, weight_decay=.01, fused=True)
    origin = [v for v in model.state_dict().values() if v.is_floating_point()]
    shadow = [v for v in ema.state_dict().values() if v.is_floating_point()]
    history, losses = [], []
    print("training",args.variant,args.steps,args.batch,params(model),flush=True)
    for step in range(1, args.steps + 1):
        x, fg, ix, targets = sampler.batch(args.batch)
        gain = torch.rand((len(x),1,1,1), device="cuda") * .36 + .82
        x = (x.float()*gain/255.).clamp_max(1.)
        factor = step/220 if step<=220 else .05+.475*(1+math.cos(math.pi*(step-220)/(args.steps-220)))
        for g,rate in zip(optimizer.param_groups, (.00019,.0015)):
            g["lr"] = rate*factor
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(x)
        loss = detector.objective(outputs, fg, ix, targets)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(shadow, origin, max(.006, 2/(step+1)))
        losses.append(float(loss.detach()))
        if step in (1,10,50,args.steps) or step%100 == 0:
            row = dict(step=step, loss=float(np.mean(losses)), grad=float(grad),
                       elapsed=round(time.perf_counter()-start, 3),
                       peak_mib=torch.cuda.max_memory_reserved()//2**20)
            require(math.isfinite(row["loss"]), "Non-finite training objective")
            history.append(row)
            print(row, flush=True)
            losses.clear()
    state = ema.cpu().state_dict()
    path = folder/"ema.pt"
    with path.open("xb") as stream:
        torch.save(state, stream)
    restored = torch.load(path, weights_only=True, map_location="cpu")
    check = build(args.variant)
    check.load_state_dict(restored, strict=True)
    require(all(torch.equal(state[k], v) for k,v in check.state_dict().items()), "Checkpoint mismatch")
    require(sources == source_hashes() and cache_digest == digest(root/"train.json"), "Source changed")
    report = dict(variant=args.variant, train_names=NAMES["train"], init=RESNET,
                  sha256=digest(path), parameters=params(model), samples=cache_digest,
                  steps=args.steps, batch=args.batch, seed=args.seed, side=SIDE,
                  trace=history, source=sources["semantic.py"], grid="mask",
                  guidance_levels=([4, 5] if args.variant=="high" else [2, 3]),
                  supervision=sources["det_cnn.py"], sources=sources, images=3090,
                  boxes=9127, skipped_empty=8, samples_seen=args.steps*args.batch,
                  optimizer="AdamW", weight_decay=.01, rates=[.00019,.0015], warmup=220,
                  schedule="cosine to 5 percent", precision="BF16 autocast, FP32 objective",
                  ema_min_update=.006, grad_clip=5., seconds=time.perf_counter()-start)
    save(folder/"train.json", report)
    print("verified", args.variant, report["sha256"], flush=True)


def val(args):
    folder = args.out
    require(not any((folder/f).exists() for f in ("multi.json","infer.json")), "VAL already exists")
    info = read(folder/"train.json")
    for key in ("variant","seed","steps","batch"):
        require(getattr(args,key)==info[key], "VAL invocation differs from training: "+key)
    net = load(folder).to(device="cuda", memory_format=torch.channels_last)
    # Reuse the previous VAL roster. Never request the test roster or any test member.
    roster = names(args.work, "val")
    source = args.root/"annotations/train2017.json"
    require(digest(source) == TRAIN, "Unexpected training image index")
    index = {row["file_name"]: row["id"] for row in read(source)["images"]}
    require(len(roster)==552 and set(roster)<=index.keys(), "VAL roster mismatch")
    archive = Archive(args.root)
    rows = {}
    start = time.perf_counter()
    try:
        for step, filename in enumerate(roster, 1):
            views = inference.detect_views(net, archive.image(filename), SIZES, 4)
            proposals = inference.fuse(list(views.values()))
            require(len(proposals)<=100 and all(
                0<=x1<x2<=800 and 0<=y1<y2<=800 and .005<=s<=1
                for x1,y1,x2,y2,s in proposals), "Invalid candidate")
            require(all(a[4]>=b[4] for a,b in zip(proposals, proposals[1:])), "Order changed")
            rows[str(index[filename])] = proposals
            if step%100 == 0:
                print("val", step, round(time.perf_counter()-start, 2), flush=True)
    finally:
        archive.close()
    elapsed = time.perf_counter()-start
    require(len(rows)==552, "Duplicate image IDs")
    require(digest(folder/"ema.pt")==info["sha256"] and source_hashes()==info["sources"], "Identity changed")
    dest = folder/"multi.json"
    save(dest, rows)
    require(read(dest)==rows, "VAL array readback error")
    multi = dict(sha256=digest(dest), boxes=sum(map(len, rows.values())))
    save(folder/"infer.json", dict(images=len(rows), elapsed=elapsed, results=dict(multi=multi),
        weights=info["sha256"], source=info["source"], variant=args.variant, seed=args.seed,
        sizes=list(SIZES), rotations=4, views=16, roster=NAMES["val"], fps=len(rows)/elapsed,
        peak_mib=torch.cuda.max_memory_reserved()//2**20, grid="mask", coordinates="continuous raster box edges"))
    print("verified VAL", elapsed, multi, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("fit","val"))
    for name in ("root","work","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--init", type=Path)
    p.add_argument("--seed", type=int, default=8201)
    p.add_argument("--steps", type=int, default=10500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.202)
    (fit if args.task=="fit" else val)(args)


if __name__=="__main__":
    main()
