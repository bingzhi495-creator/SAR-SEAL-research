"""Matched-budget ScaleNet detector training and VAL552 export for the night queue.

fit and val take --root HRSID_JPG --work PRIVATE_WORK --out RUN_DIR
--init RESNET50 --seed 8201 --steps 10500 --batch 8 --variant base|detail.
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
VARIANTS = ("base", "detail")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def source_hashes():
    return {p.name: digest(p) for p in [
        Path(__file__), Path(old.__file__), Path(detector.__file__), Path(inference.__file__),
        PREVIOUS/"det_cnn_data.py", PREVIOUS/"phase.py", PREVIOUS.parent/"rfdetr_prompt_20261222"/"data.py",
    ]}


def residual(cin, hidden, cout):
    tail = nn.Conv2d(hidden, cout, 1, bias=False)
    nn.init.zeros_(tail.weight)
    return nn.Sequential(detector.conv(cin, hidden, 1), detector.conv(hidden, hidden, 3), tail)


class CellTexture(nn.Module):
    """Expose 16 native spatial phases per stride-4 cell before further mixing."""
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.phase = residual(48, 32, 48)

    def forward(self, inputs):
        # ScaleNet's channels 1:4 are log intensity and its two axial differences.
        # Spatial-to-channel packing preserves position within the native 4x4 cell.
        detail = F.pixel_unshuffle(inputs[:, 1:4], 4)
        return self.original(inputs) + self.phase(detail)


class ForegroundGeometry(nn.Module):
    """Condition both localization and confidence on the current occupancy geometry."""
    def __init__(self, original):
        super().__init__()
        self.original = original
        # Foreground resolution is stride 2. Support spans 12x12 input pixels,
        # sampled at the true stride-4 centers with no grid interpolation.
        axis = torch.linspace(-1., 1., 6)
        v, u = torch.meshgrid(axis, axis, indexing="ij")
        weight = torch.exp(-1.5*(u.square()+v.square()))
        weight = weight / weight.sum()
        self.register_buffer("moments", torch.stack([
            weight, weight*u, weight*v, weight*u*u, weight*v*v, weight*u*v
        ]).unsqueeze(1))
        self.correction = residual(7, 24, 80)

    def forward(self, features):
        # The existing align block gets [semantic features, 4 foreground probabilities].
        mask = F.pixel_shuffle(features[:, -4:], 2)
        stats = F.conv2d(mask, self.moments, stride=2, padding=2)
        occupancy = stats[:, :1]
        # A background floor attenuates moment terms where the mass is negligible.
        mx, my, xx, yy, xy = (stats[:, 1:] / (occupancy + .025)).chunk(5, dim=1)
        ambiguity = F.avg_pool2d(4*mask*(1-mask), kernel_size=6, stride=2, padding=2)
        signal = torch.cat((occupancy, mx, my, xx-mx.square(), yy-my.square(),
                            xy-mx*my, ambiguity), dim=1)
        return self.original(features) + self.correction(signal)


def build(variant, init=None):
    require(variant in VARIANTS, "Unknown detector variant")
    net = old.ScaleNet(init)
    if variant == "detail":
        # All existing weights are initialized before new branches consume any RNG.
        net.texture = CellTexture(net.texture)
        net.align = ForegroundGeometry(net.align)
    return net


def load(folder):
    """Return a verified CPU evaluation model from a completed training branch."""
    folder = Path(folder)
    info = read(folder/"train.json")
    require(info["train_names"] == NAMES["train"] and info["init"] == RESNET, "Training identity")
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
                  trace=history, source=sources["det_experiment.py"],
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
        peak_mib=torch.cuda.max_memory_reserved()//2**20, coordinates="continuous raster box edges"))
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
    p.add_argument("--variant", choices=VARIANTS, default="base")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.202)
    (fit if args.task=="fit" else val)(args)


if __name__=="__main__":
    main()
