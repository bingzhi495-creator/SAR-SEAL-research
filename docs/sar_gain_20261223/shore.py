"""Native mask refinement with signed radiometric profiles.

fit --root JPG --work PREVIOUS --out MODEL --variant {profile,mean,jitter,edge,base}
val --root JPG --work PREVIOUS --out MODEL --folder NEW_VALIDATION_FOLDER
diagnose --work PREVIOUS --device cpu

Only the TRAIN cache is read during fitting and diagnosis. The validation
entry point requires a fixed, non-oracle VAL proposal and field receipt.
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sar_night_20261223"))
import boundary as previous
from boundary import (Archive, NAMES, SIZE, checked_cache, digest, native,
                      objective, predict, read, roster, sample_fields, save)

VARIANTS = ("base", "edge", "jitter", "mean", "profile")
RADII = (1., 2., 4., 6.)


def dependencies():
    return {name: digest(Path(sys.modules[name].__file__)) for name in
            ("boundary", "native", "detail_data", "decide", "crops", "data")}


def profiles(grid, image, planes):
    """Return symmetric and antisymmetric responses along the inward normal."""
    # The centered area and vertex planes share the native image phase.
    # The half-cell-shifted COCO area plane remains a separate decoder input.
    m = .5 * (planes[:, 1:2] + planes[:, 2:3])
    pad = F.avg_pool2d(F.pad(m, (2, 2, 2, 2), mode="replicate"), 3, 1)
    dx = pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2]
    dy = pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1]
    scale = (2. / SIZE) * torch.rsqrt(dx.square() + dy.square() + .01)
    step = torch.cat([dx * scale, dy * scale], 1).permute(0, 2, 3, 1)
    z = torch.log1p(8 * image) / math.log(9.)
    # Collapse the ray dimension into grid height for a single sampler call.
    samples = torch.cat([grid + r * step for r in RADII + tuple(-r for r in RADII)], 1)
    response = F.grid_sample(z, samples, mode="bilinear", padding_mode="border",
                             align_corners=False).reshape(len(m), 2 * len(RADII), SIZE, SIZE)
    inner, outer = response.chunk(2, 1)
    return (inner + outer) * .5 - z, inner - outer


class Shore(previous.Boundary):
    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        # Preserve the previous edge direction pairing and displacement decoder.
        super().__init__("base" if variant == "base" else "edge")
        self.arm = variant
        if variant in ("mean", "profile"):
            self.entry[0] = previous.conv(24 + 2 * len(RADII), 32, 3)

    def features(self, image, planes):
        old = super().features(image, planes)
        if self.arm not in ("mean", "profile"):
            return old
        with torch.autocast(device_type=image.device.type, enabled=False):
            even, odd = profiles(self.grid, image.float(), planes.float())
            # Both inputs encode the same pair mean and contrast magnitude.
            # Only the profile arm explicitly says which side was brighter.
            side = odd if self.arm == "profile" else odd.abs()
            return torch.cat([old, even, side], 1)


def perturb(planes, grid, generator, strength):
    """Apply a shared source-coordinate error to the three coarse priors only."""
    if strength == 0.:
        return planes
    r = torch.rand((len(planes), 1, 1, 5), device=planes.device, generator=generator)
    choice, mix, sign = r[..., :3].split(1, -1)
    # Couple both lattice priors to the same displaced object. Images and both
    # native labels stay put. Leave half of each population unperturbed in expectation.
    offset = (r[..., 3:] - .5) * (2 * .65 * strength * 2 / SIZE)
    moved = F.grid_sample(planes, grid + offset, mode="bilinear",
                          padding_mode="border", align_corners=False)
    direction = torch.where(sign < .5, -1., 1.)
    envelope = F.max_pool2d(planes * direction, 3, 1, 1) * direction
    resized = planes + strength * (.1 + .25 * mix) * (envelope - planes)
    return torch.where(choice < .30, moved,
                       torch.where(choice < .50, resized, planes))


def load(out, variant=None):
    info = read(out / "train.json")
    if variant is not None and info["variant"] != variant:
        raise ValueError("Requested variant differs from checkpoint")
    if (info["source"] != digest(Path(__file__)) or info["sources"] != dependencies()
            or info["sha256"] != digest(out / "ema.pt")):
        raise ValueError("Model source or weights changed")
    model = Shore(info["variant"])
    model.load_state_dict(torch.load(out / "ema.pt", map_location="cpu", weights_only=True),
                          strict=True)
    return model.eval().requires_grad_(False)


def fit(a, device):
    if (a.out / "ema.pt").exists() or (a.out / "train.json").exists():
        raise FileExistsError("Choose a new checkpoint directory")
    a.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    source, sources = digest(Path(__file__)), dependencies()
    torch.manual_seed(a.seed)
    batch_rng = torch.Generator(device=device).manual_seed(a.seed + 1)
    geom_rng = torch.Generator(device=device).manual_seed(a.seed + 2)
    model = Shore(a.variant).to(device=device, memory_format=torch.channels_last)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00125, weight_decay=.01,
                                  fused=device.type == "cuda")
    bank, pins = checked_cache(a.work, device)

    def floats(net):
        return [v for v in net.state_dict().values() if v.is_floating_point()]

    def rand():
        return torch.rand(a.batch, 1, 1, 1, device=device, generator=batch_rng)

    current, averaged = floats(model), floats(ema)
    jitter = a.variant in ("jitter", "mean", "profile")
    losses, trace = [], []
    for step in range(1, a.steps + 1):
        idx = torch.randint(len(bank), (a.batch,), device=device, generator=batch_rng)
        sample = bank[idx].float()
        gray = (sample[:, :1] * ((.88 + .24 * rand()) / 255)).clamp_max(1)
        labels = sample[:, 1:3]
        planes = torch.logit(sample[:, 3:] / 255, eps=.001)
        planes = (planes * (.78 + .44 * rand()) + (.5 * rand() - .25)).sigmoid()
        if jitter:
            # Anneal the perturbation during the last fifth of training.
            strength = min(1., 5 * (a.steps - step) / a.steps)
            planes = perturb(planes, model.grid, geom_rng, strength)
        lr = .00125 * min(1., step/min(160, max(1, a.steps//10))) * (.53+.47*math.cos(math.pi*step/a.steps))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            logits = model(gray, planes)
        loss = objective(logits, labels)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(averaged, current, max(.008, 3/(step+2)))
        losses.append(loss.detach())
        if step in (1, 10, a.steps) or step % 100 == 0:
            stat = dict(step=step, loss=torch.stack(losses).mean().item(), grad=float(grad), lr=lr,
                        seconds=time.perf_counter()-start,
                        peak_mib=torch.cuda.max_memory_reserved()/2**20 if device.type=="cuda" else 0)
            losses.clear()
            trace.append(stat)
            print(a.variant, stat, flush=True)
    if source != digest(Path(__file__)) or sources != dependencies():
        raise ValueError("Changed source during fit")
    ck = a.out / "ema.pt"
    with ck.open("xb") as f:
        torch.save(ema.cpu().state_dict(), f)
    save(a.out / "train.json", dict(variant=a.variant, seed=a.seed, batch=a.batch, steps=a.steps,
         examples=len(bank), parameters=sum(p.numel() for p in model.parameters()),
         jitter=jitter, radii=RADII if a.variant in ("profile", "mean") else [],
         source=source, sources=sources, sha256=digest(ck), trace=trace, **pins))
    restored = load(a.out, a.variant)
    if any(not torch.equal(v, restored.state_dict()[k]) for k, v in ema.state_dict().items()):
        raise RuntimeError("EMA round trip failed")


@torch.inference_mode()
def validate(a, device):
    target = a.folder / "main_native"
    if target.exists():
        raise FileExistsError("Choose a new folder for native predictions")
    path = a.folder / "boxes.json"
    records = read(path)
    meta = records["meta"]
    if meta["split"] != "val" or meta["oracle"] or meta["roster"] != NAMES["val"]:
        raise ValueError("Only ordinary validation detection proposals are supported")
    folder = a.folder / "main"
    info = read(folder / "fields.json")
    if info["proposals"] != digest(path) or info["meta"] != meta:
        raise ValueError("Fields refer to a different set of proposals")
    for name in ("geometry.npy", "p.npy", "q.npy"):
        if digest(folder / name) != info["cache"][name]:
            raise ValueError("Invalid field " + name)
    files = roster(a.root, a.work, "val")
    if [str(i) for i in files] != list(records["data"]) or len(files) != meta["images"]:
        raise ValueError("Validation roster or order changed")
    model = load(a.out, a.variant).to(device=device, memory_format=torch.channels_last)
    params = read(a.out / "train.json")
    n = meta["boxes"]
    fields = np.load(folder / "p.npy", mmap_mode="r", allow_pickle=False)
    geo = np.load(folder / "geometry.npy", mmap_mode="r", allow_pickle=False)
    if len(fields) != n or geo.shape != (n, 3) or sum(map(len, records["data"].values())) != n:
        raise ValueError("Mismatched field dimensions")
    target.mkdir()
    output = np.lib.format.open_memmap(target / "x.npy", mode="w+", dtype="float16",
                                       shape=(n, 2, SIZE, SIZE))
    origins = np.empty((n, 2), dtype=np.int64)
    stream = Archive(a.root)
    start = time.perf_counter()
    cursor, rows = 0, []
    try:
        for iid, filename in files.items():
            gray = stream.image(filename)
            for box in records["data"][str(iid)]:
                origin = np.rint((np.asarray(box[:2])+box[2:4])*.5 - SIZE/2).astype(int)
                origins[cursor] = origin
                g = geo[cursor].copy()
                g[:2] -= origin
                rows.append((native(gray, origin), sample_fields(fields[cursor], g)))
                cursor += 1
                if len(rows) == a.batch or cursor == n:
                    output[cursor-len(rows):cursor] = predict(model, rows)
                    rows.clear()
    finally:
        stream.close()
    if cursor != n or rows:
        raise ValueError("Incomplete validation predictions")
    output.flush()
    del output
    with (target / "origin.npy").open("xb") as f:
        np.save(f, origins, allow_pickle=False)
    if params["source"] != digest(Path(__file__)) or params["sources"] != dependencies():
        raise ValueError("Changed source during validation")
    save(target / "native.json", dict(source=params["source"], elapsed=time.perf_counter()-start,
         sources=params["sources"], images=len(files), boxes=n, fields=digest(folder / "fields.json"),
         weight=params["sha256"], sha256=digest(target / "x.npy"),
         origin=digest(target / "origin.npy"), variant=params["variant"]))


@torch.inference_mode()
def diagnose(a, device):
    """Characterize the training cache. These conditional rates are not AP."""
    bank, _ = checked_cache(a.work, device)
    grid = Shore("edge").grid.to(device)
    samples = []
    for batch in bank.split(a.batch):
        x = batch.float()
        p = x[:, 3:] / 255
        _, diff = profiles(grid, x[:, :1] / 255, p)
        v = p[:, 2:3]
        keep = ((v > .35) & (v < .65)).flatten()
        samples.append(torch.cat([v, x[:, 2:3], diff], 1).movedim(1, -1).reshape(
            -1, 2 + len(RADII))[keep].cpu())
    data = torch.cat(samples).numpy()
    report = dict(train_windows=len(bank), pixels=len(data), profile={})
    mid = (data[:, 0] >= .45) & (data[:, 0] < .55)
    for i, r in enumerate(RADII):
        diff = data[:, 2+i]
        row = dict(mean=float(diff.mean()), inward_brighter=float((diff > 0).mean()))
        for name, keep in (("positive", diff > .05), ("negative", diff < -.05),
                           ("weak", abs(diff) <= .05)):
            target = data[keep & mid, 1]
            row[name] = dict(pixels=len(target), filled=int(target.sum()))
        report["profile"][str(r)] = row
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("fit", "val", "diagnose"))
    parser.add_argument("--work", type=Path, required=True)
    for key in ("root", "out", "folder"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=8401)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=24)
    args = parser.parse_args()
    if min(args.steps, args.batch) <= 0:
        parser.error("steps and batch must be positive")
    if args.task != "diagnose":
        if not args.root or not args.out:
            parser.error("fit and val require --root and --out")
        if args.task == "val" and not args.folder:
            parser.error("val requires --folder")
        if args.task == "fit" and args.variant is None:
            args.variant = "profile"
        dest = args.out if args.task == "fit" else args.folder / "main_native"
        if dest.resolve().is_relative_to(args.work.resolve()):
            parser.error("The prior run directory is read-only")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.20)
    dict(fit=fit, val=validate, diagnose=diagnose)[args.task](args, torch.device(args.device))


if __name__ == "__main__":
    main()
