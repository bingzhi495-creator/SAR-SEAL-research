"""Paired native-grid boundary experiment. Only TRAIN caches and VAL images.

fit --root JPG --work PREVIOUS --out MODEL --variant {base,edge}
val --root JPG --work PREVIOUS --out MODEL --folder NEW_VALIDATION_FOLDER

Both arms sample coarse logits along local normals. Only the image-to-mask
direction pairing differs. No detection scores or candidate counts are changed.
"""
import argparse
from copy import deepcopy
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sar_design_20261222"))
from native import sample_fields
from detail_data import Archive, NAMES, digest, native, read, roster, save

SIZE = 128
VARIANTS = ("base", "edge")


def differences():
    """Four axes at two radii. Normalize the longer diagonal baseline."""
    kernels = torch.zeros(8, 1, 5, 5)
    for i, (dx, dy) in enumerate(((1, 0), (0, 1), (1, 1), (1, -1))):
        for j, radius in enumerate((1, 2)):
            w = 1 / math.hypot(dx, dy)
            kernel = kernels[4*j+i, 0]
            kernel[2+radius*dy, 2+radius*dx] = w
            kernel[2-radius*dy, 2-radius*dx] = -w
    return kernels


def conv(cin, cout, kernel=1, groups=1, dilation=1):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, padding=dilation*(kernel//2),
                                   groups=groups, dilation=dilation, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU())


class CrossScale(nn.Module):
    """Parallel local and dilated responses with channel exchange."""
    def __init__(self, width):
        super().__init__()
        h = width//2
        self.near = conv(h, h, 3, 4)
        self.far = conv(h, h, 3, 4, 2)
        self.exchange = nn.Sequential(nn.ChannelShuffle(2), conv(width, width))

    def forward(self, x):
        a, b = x.chunk(2, 1)
        return x + self.exchange(torch.cat((self.near(a), self.far(b)), 1))


class Boundary(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.register_buffer("filters", differences())
        axis = (torch.arange(SIZE, dtype=torch.float32)+.5)*2/SIZE-1
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("grid", torch.stack((x, y), -1)[None], persistent=False)
        self.entry = nn.Sequential(conv(24, 32, 3), CrossScale(32))
        self.context = nn.Sequential(nn.PixelUnshuffle(2), conv(128, 64),
                                     CrossScale(64), CrossScale(64),
                                     conv(64, 128), nn.PixelShuffle(2))
        self.decode = nn.Sequential(conv(64, 32, 3), CrossScale(32), nn.Conv2d(32, 4, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def features(self, image, planes):
        # The centered area and integer fill occupy the same image phase.
        a, m, v = planes.split(1, 1)
        z = torch.log1p(8 * image) / math.log(9.)
        local = F.avg_pool2d(z, 7, 1, 3, count_include_pad=False)
        intensity = torch.cat([z, .5*(m+v)], 0)
        response = F.conv2d(F.pad(intensity, (2, 2, 2, 2), mode="replicate"), self.filters)
        img, mask = response.float().abs().chunk(2, 0)
        def axes(t):
            return t.reshape(len(t), 2, 4, SIZE, SIZE)
        i, q = axes(img), axes(mask)
        i0, q0 = i.mean(2), q.mean(2)
        # base averages the image response across the four directions at each
        # radius. Both arms retain direction-resolved mask contrast, the two
        # radial means, and the same unrestricted image and mask channels.
        energy = i if self.variant == "edge" else i0.unsqueeze(2).expand_as(i)
        aligned = (energy * q).flatten(1, 2)
        return torch.cat([image, z, local, z-local, a, m, v, m-a, v-m,
                          (v-m).abs(), 4*a*(1-a), 4*v*(1-v), i0, q0, aligned], 1)

    def resample(self, anchor, shifts):
        # Separate normals for cell and vertex planes. Each moves by at most
        # 1.35 native pixels. Weak gradients attenuate motion on flat regions.
        flat = anchor.reshape(-1, 1, SIZE, SIZE)
        pad = F.pad(flat, (1, 1, 1, 1), mode="replicate")
        dx = pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2]
        dy = pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1]
        length = torch.rsqrt(dx.square()+dy.square()+.04)
        scale = (1.35*2/SIZE) * shifts.reshape_as(flat).tanh() * length
        offsets = torch.cat([dx * scale, dy * scale], 1).permute(0, 2, 3, 1)
        logits = torch.logit(flat.clamp(.002, .998))
        shifted = F.grid_sample(logits, self.grid + offsets, mode="bilinear",
                                padding_mode="border", align_corners=False)
        return shifted.reshape_as(anchor)

    def forward(self, image, planes):
        x = self.features(image, planes).contiguous(memory_format=torch.channels_last)
        here = self.entry(x)
        coarse = self.context(here)
        raw = self.decode(torch.cat((here, coarse), 1)).float()
        displacement, residual = raw.chunk(2, 1)
        # References are the already aligned area and unshifted vertex field.
        # Use FP32 grid coordinates even inside BF16 autocast.
        with torch.autocast(device_type=image.device.type, enabled=False):
            moved = self.resample(planes[:, (0, 2)].float(), displacement)
        return moved + residual


def objective(logits, truth):
    """Region supervision and agreement of normalized native edge mass."""
    prob = logits.sigmoid()
    dims = (-2, -1)
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    band = F.max_pool2d(truth, 5, 1, 2) + F.max_pool2d(-truth, 5, 1, 2)
    region = 1 - (2*(prob*truth).sum(dims)+1) / ((prob+truth).sum(dims)+1)
    focused = (bce*band).sum(dims) / band.sum(dims).clamp_min(1)
    # Squared Hellinger distance over horizontal and vertical edge locations.
    # Keep the two axes distinct, avoid artificial edges along the crop border.
    def mass(t):
        dx = (t[..., 1:] - t[..., :-1]).abs().flatten(2)
        dy = (t[..., 1:, :] - t[..., :-1, :]).abs().flatten(2)
        return torch.cat((dx, dy), -1)
    wanted, given = mass(truth), mass(prob)
    total = wanted.sum(-1)
    norm = ((given.sum(-1)+1e-4) * total.clamp_min(1)).sqrt()
    overlap = (wanted * (given+1e-7).sqrt()).sum(-1) / norm
    distance = torch.where(total > 0, 1-overlap.clamp(max=1), 0.)
    return (region + 5*bce.mean(dims) + .60*focused + .32*distance).mean()


def checked_cache(work, device):
    images, prior = work / "native", work / "polish"
    index = read(images / "index.json")
    meta = read(prior / "index.json")
    if index["train"] != NAMES["train"] or meta["cache"] != digest(images / "index.json"):
        raise ValueError("Mismatched TRAIN cache identities")
    if index["kept"] != 8901 or set(meta["chunks"]) != set(index["bins"]):
        raise ValueError("Unexpected TRAIN population")
    n = index["kept"]
    bank = torch.empty((n, 6, SIZE, SIZE), dtype=torch.uint8, device=device)
    offset = 0
    for name in sorted(index["bins"]):
        if Path(name).name != name or not name.endswith(".npz"):
            raise ValueError("Invalid cache member")
        raw = images / name
        cached = prior / (raw.stem + ".npy")
        if digest(raw) != index["bins"][name] or digest(cached) != meta["chunks"][name]:
            raise ValueError("Corrupt cache member " + name)
        with np.load(raw, allow_pickle=False) as chunk:
            pix = chunk["native"]
        fields = np.load(cached, allow_pickle=False)
        if (pix.shape != fields.shape or pix.shape[1:] != (3, SIZE, SIZE)
                or pix.dtype != np.uint8 or fields.dtype != np.uint8 or pix[:, 1:].max() > 1):
            raise ValueError("Unexpected native planes")
        bank[offset:offset+len(pix)].copy_(torch.from_numpy(np.concatenate([pix, fields], 1)))
        offset += len(pix)
    if offset != n:
        raise ValueError("Incorrect cache length")
    return bank, dict(train_names=index["train"], native_index=meta["cache"],
                      features=digest(prior / "index.json"), dual_weight=meta["weight"])


def load(out, variant=None):
    out = Path(out)
    info = read(out / "train.json")
    if variant is not None and variant != info["variant"]:
        raise ValueError("Requested variant differs from checkpoint")
    if info["source"] != digest(Path(__file__)) or info["sha256"] != digest(out / "ema.pt"):
        raise ValueError("Boundary source or weights changed")
    model = Boundary(info["variant"])
    model.load_state_dict(torch.load(out / "ema.pt", map_location="cpu", weights_only=True), strict=True)
    return model.eval().requires_grad_(False)


def fit(a, device):
    if (a.out / "ema.pt").exists() or (a.out / "train.json").exists():
        raise FileExistsError("Choose a new model directory")
    a.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    torch.manual_seed(a.seed)
    batch_rng = torch.Generator(device=device).manual_seed(a.seed + 1)
    model = Boundary(a.variant).to(device=device, memory_format=torch.channels_last)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00125, weight_decay=.01, fused=device.type == "cuda")
    bank, pins = checked_cache(a.work, device)
    def floats(net):
        return [v for v in net.state_dict().values() if v.is_floating_point()]
    current, averaged = floats(model), floats(ema)
    trace = []
    def rand():
        return torch.rand(a.batch, 1, 1, 1, device=device, generator=batch_rng)
    losses = []
    for step in range(1, a.steps + 1):
        idx = torch.randint(len(bank), (a.batch,), device=device, generator=batch_rng)
        sample = bank[idx].float()
        # Do not rotate or flip a fixed half-pixel phase. Perturb intensity and
        # calibration independently while preserving the two raster targets.
        gray = (sample[:, :1] * ((.88+.24*rand())/255)).clamp_max(1)
        labels = sample[:, 1:3]
        planes = torch.logit(sample[:, 3:]/255, eps=.001)
        planes = (planes*(.78+.44*rand()) + (.5*rand()-.25)).sigmoid()
        lr = .00125 * min(1., step/min(160, max(1, a.steps//10))) * (.53+.47*math.cos(math.pi*step/a.steps))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type=="cuda", dtype=torch.bfloat16):
            out = model(gray, planes)
        loss = objective(out, labels)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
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
    ck = a.out / "ema.pt"
    with ck.open("xb") as f:
        torch.save(ema.cpu().state_dict(), f)
    save(a.out / "train.json", dict(variant=a.variant, seed=a.seed, batch=a.batch, steps=a.steps,
         examples=len(bank), parameters=sum(p.numel() for p in model.parameters()),
         source=digest(Path(__file__)), sha256=digest(ck), trace=trace, **pins))
    restored = load(a.out, a.variant)
    if any(not torch.equal(v, restored.state_dict()[k]) for k, v in ema.state_dict().items()):
        raise RuntimeError("EMA round trip failed")


@torch.inference_mode()
def predict(model, rows):
    device = next(model.parameters()).device
    gray, cues = map(np.stack, zip(*rows))
    x = torch.from_numpy(gray).to(device).float()[:, None] / 255
    p = torch.from_numpy(cues).to(device).float()
    with torch.autocast(device_type=device.type, enabled=device.type=="cuda", dtype=torch.bfloat16):
        logits = model(x, p)
    output = logits.sigmoid().half().cpu().numpy()
    if not np.isfinite(output).all():
        raise FloatingPointError("Invalid native probabilities")
    return output


def validate(a, device):
    target = a.folder / "main_native"
    if target.exists():
        raise FileExistsError("Choose a fresh validation folder without main_native")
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
    cursor = 0
    rows = []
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
    save(target / "native.json", dict(source=digest(Path(__file__)), elapsed=time.perf_counter()-start,
         images=len(files), boxes=n, fields=digest(folder / "fields.json"), weight=params["sha256"],
         sha256=digest(target / "x.npy"), origin=digest(target / "origin.npy"), variant=params["variant"]))


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("fit", "val"))
    for key in ("root", "work", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--folder", type=Path)
    cli.add_argument("--seed", type=int, default=8301)
    cli.add_argument("--steps", type=int, default=4000)
    cli.add_argument("--batch", type=int, default=24)
    cli.add_argument("--variant", choices=VARIANTS)
    args = cli.parse_args()
    if args.task == "fit" and args.variant is None:
        args.variant = "edge"
    if args.task == "val" and args.folder is None:
        cli.error("val requires --folder")
    if min(args.steps, args.batch) <= 0:
        cli.error("steps and batch must be positive")
    dest = args.out if args.task == "fit" else args.folder / "main_native"
    for subdir in ("native", "polish"):
        if dest.resolve().is_relative_to((args.work / subdir).resolve()):
            cli.error("Training caches are read-only")
    return args


if __name__ == "__main__":
    args = parse()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.20)
    (fit if args.task == "fit" else validate)(args, torch.device("cuda"))
