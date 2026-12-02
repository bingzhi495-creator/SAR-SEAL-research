"""Local frozen visual embeddings of ordinary paired SAR and native RD views."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from paired import read_data

HERE = Path(__file__).resolve().parent
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
VIEWS = (
    ("sar", "sar", None), ("rd", "rd", None),
    ("sar_target", "sar", "sar_target_mask"), ("sar_fake", "sar", "sar_fake_mask"),
    ("rd_target", "rd", "rd_target_mask"), ("rd_fake", "rd", "rd_fake_mask"),
)


def scale_image(x):
    a, mid, b = np.quantile(x, [.01, .5, .99], axis=(1, 2))
    d = np.maximum(b-a, 1e-8)
    flat = (x-a[:, None, None]) / d[:, None, None]
    return flat.clip(0., 1.).astype("f4"), ((mid-a)/d).clip(0., 1.).astype("f4")


def load_frozen(name, model_dir):
    if name == "dinov2":
        from transformers import Dinov2Model
        model = Dinov2Model.from_pretrained(str(model_dir), local_files_only=True)
        return model.eval(), 112, MEAN, STD, lambda m, x: m(x).last_hidden_state[:, 1:]
    from pe_teacher import load_teacher
    return load_teacher(model_dir)


def brightness(images):
    x = images.reshape(len(images), -1).astype("f8")
    center = x.mean(axis=1)
    scale = np.maximum(x.std(axis=1), 1e-6)
    skew = np.clip((((x-center[:, None])/scale[:, None])**3).mean(axis=1), -10, 10)
    distribution = np.quantile(x, [.01,.05,.1,.25,.5,.75,.9,.95,.99], axis=1).T
    return np.column_stack((center, scale, skew, distribution)).astype("f4")


def embedding(images, model, encode, size, mean, std, batch):
    scale = torch.tensor(std).reshape(1, 3, 1, 1)
    offset = torch.tensor(mean).reshape(1, 3, 1, 1)
    piece = []
    range_piece = []
    with torch.inference_mode():
        for part in np.array_split(images, max(1, (len(images)+batch-1)//batch)):
            in_tensor = F.interpolate(torch.from_numpy(part[:, None]), size=(size,size),
                                      mode="bilinear", align_corners=False).expand(-1,3,-1,-1)
            out = encode(model, (in_tensor - offset) / scale)
            if out.ndim == 3:
                assert out.shape[1] == 64
                assert torch.isfinite(out).all()
                row_col = out.reshape(len(out), 8, 8, out.shape[-1])
                range_piece.append(row_col.mean(dim=1).cpu().numpy())
                out = out.mean(dim=1)
            assert out.ndim == 2 and len(out) == len(part)
            assert torch.isfinite(out).all()
            piece.append(out.detach().cpu().numpy())
    return np.concatenate(piece), np.concatenate(range_piece) if range_piece else None


def run(data, project, name, model_dir, deps):
    if deps:
        sys.path.insert(0, str(deps))
    torch.set_num_threads(6)
    model, size, mean, std, encode = load_frozen(name, model_dir)
    model.eval().requires_grad_(False)
    groups = read_data(data, project, with_masks=True)
    folder = data / HERE.name
    folder.mkdir(exist_ok=True)
    receipt = {}
    for group_name in ("train", "development"):
        start = time.monotonic()
        group = groups[group_name]
        base = {k:scale_image(group[k]) for k in ("sar", "rd")}
        saved = {"index": group["index"]}
        readouts = VIEWS if group_name == "development" else VIEWS[:2]
        for label, domain, mask in readouts:
            grid, fill = base[domain]
            if mask:
                grid = np.where(group[mask], fill[:, None, None], grid)
            if mask is None:
                saved[domain+"_brightness"] = brightness(group[domain])
            saved[label], band = embedding(grid, model, encode, size, mean, std, 16)
            if band is not None:
                saved[label+"_range"] = band
        saved["mask_valid"] = group["mask_valid"]
        target = folder / f"{name}_{group_name}.npz"
        np.savez_compressed(target, **saved)
        receipt[group_name] = dict(rows=len(group["index"]), embed_width=saved["sar"].shape[-1],
            range_bins=saved["sar_range"].shape[1] if "sar_range" in saved else None, views=[x[0] for x in readouts], with_equal_area_real_sham_masks=int(saved["mask_valid"].sum()),
            feature_archive_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            local_seconds=round(time.monotonic()-start,3))
        print(name, group_name, receipt[group_name]["local_seconds"], flush=True)
    summary = dict(model=name, resize_to=size, channels=3, resize="bilinear", parameters=sum(
        v.numel() for v in model.parameters()), trainable_parameters=0, groups=receipt)
    (HERE/f"{name}_features.json").write_text(
        json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    cli.add_argument("name", choices=("dinov2", "pe"))
    cli.add_argument("model_dir", type=Path)
    cli.add_argument("--deps", type=Path)
    opts = cli.parse_args()
    run(opts.data, opts.project, opts.name, opts.model_dir, opts.deps)

