"""Replay ordinary dual-channel center checkpoints on the four historical grids."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import maximum_filter
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "range_band_randomized_control"))
import audit

EARLY = ("20200719", "20200724")
DAYS = EARLY + audit.DAYS
SEEDS = (271, 619)
CELLS = (833033, 2243659, 1920971, 6098768)
TOLERANCE = 6e-6


def scan_inputs(data, day):
    source = data / "dense_polar_channels" / day
    return source, audit.read(source / "grid.json")["files"]


def model(data, seed, constructor, device):
    net = constructor()
    first = net.net[0]
    net.net[0] = nn.Conv2d(2, first.out_channels, first.kernel_size,
                           padding=first.padding, dilation=first.dilation)
    path = audit.ordinary(data / "dense_polar_channels" / f"aligned_{seed}.pt")
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    return net.to(device).eval()


def split(day, row, col):
    key = f"{day}/{int(row)//512}/{int(col)//512}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") % 3 == 0


def guard(index):
    return (index % 512 >= 32) & (index % 512 < 480)


def chunk_fields(source, name, day, models, device):
    with np.load(audit.ordinary(source / name), allow_pickle=False) as z:
        domain, offset, core = z["domain"], z["offset"], z["core"]
        sr, sc, h, w = core
        row, col = offset + core[:2]
        if day in EARLY and not split(day, row, col):
            return None
        bands = torch.from_numpy(np.stack((z["vh"], z["vv"]))[None]).to(device)
    with torch.inference_mode():
        logits = torch.stack([m(bands) for m in models])[:, 0, 0]
        mean = logits.mean(0).cpu().numpy()
        a, b = logits.cpu().numpy()
    core_mask = np.zeros_like(domain)
    interior = domain[sr:sr+h, sc:sc+w].copy()
    if day in EARLY:
        rows, cols = np.ogrid[row:row+h, col:col+w]
        interior &= guard(rows) & guard(cols)
    core_mask[sr:sr+h, sc:sc+w] = interior
    a_near = maximum_filter(np.where(domain, a, -np.inf), size=7, mode="constant", cval=-np.inf)
    b_near = maximum_filter(np.where(domain, b, -np.inf), size=7, mode="constant", cval=-np.inf)
    dense = dict(mean=mean, seed_271=a, seed_619=b, dense_min=np.minimum(a, b),
                 dense_near=np.maximum(np.minimum(a, b_near), np.minimum(b, a_near)))
    return dense, domain, core_mask, offset, core


def squash(pieces, suppress):
    calls = np.concatenate(pieces)
    ordered = [(float(s), int(r), int(c)) for s, r, c in calls]
    report = suppress([("sea", s, 0, 0, r, c, c*20., r*20.) for s, r, c in ordered])
    return np.asarray([(p[1], p[4], p[5]) for p in report], dtype=float).reshape(-1, 3)


def assert_archive(recomputed, expected):
    p = np.lexsort((recomputed[:, 2], recomputed[:, 1]))
    q = np.lexsort((expected[:, 2], expected[:, 1]))
    np.testing.assert_array_equal(recomputed[p, 1:], expected[q, 1:])
    error = float(np.abs(recomputed[p, 0] - expected[q, 0]).max(initial=0.))
    assert error <= TOLERANCE, error
    return dict(peaks=len(expected), max_logit_delta=error)


def add_fixed(mean, rows, local_data):
    support = np.asarray([local_data[(r, c)] for _, r, c in mean])
    valid = np.isfinite(support[:, 2])
    real = np.minimum(support[:, 0], support[:, 1])
    moved = np.minimum(support[:, 0], support[:, 2])
    for name, field in (("fixed_min", real),
                        ("fixed_common", np.where(valid, real, mean[:, 0])),
                        ("fixed_shift", np.where(valid, moved, mean[:, 0]))):
        rows[name] = np.column_stack((field, mean[:, 1:]))
    return int(valid.sum())


def date(data, project, day, models, device, peak_indices, suppress):
    source, names = scan_inputs(data, day)
    all_parts, sub_parts = defaultdict(list), defaultdict(list)
    local_data = {}
    cells = 0
    mask_file = data / "multidate_dense_control" / f"{day}_domain.npz"
    submask = np.load(audit.ordinary(mask_file), allow_pickle=False) if day not in EARLY else None
    for name in names:
        fields = chunk_fields(source, name, day, models, device)
        if fields is None:
            continue
        dense, domain, mask, offset, core = fields
        sr, sc, h, w = core
        cells += int(mask.sum())
        for key, f in dense.items():
            rr, cc = peak_indices(f, domain)
            rr, cc = rr[mask[rr, cc]], cc[mask[rr, cc]]
            rows = np.column_stack((f[rr, cc], offset[0]+rr, offset[1]+cc))
            all_parts[key].append(rows)
            if submask is not None:
                local = submask[name[:-4]]
                assert local.shape == (h, w)
                sub_parts[key].append(rows[local[rr-sr, cc-sc]])
            if key == "mean":
                moved = rr + np.where((offset[1]+cc) % 2, 30, -30)
                safe = (moved >= sr) & (moved < sr + h)
                safe[safe] = mask[moved[safe], cc[safe]]
                y = np.full(len(rr), np.nan)
                y[safe] = dense["seed_619"][moved[safe], cc[safe]]
                coords = zip(rows[:, 1], rows[:, 2])
                local_data.update(zip(coords, zip(dense["seed_271"][rr,cc], dense["seed_619"][rr,cc], y)))
    if submask is not None:
        submask.close()
    assert cells == CELLS[DAYS.index(day)]
    outputs, receipt = {}, {"search_grid_cells": cells}
    for scope, parts in (("full", all_parts), ("sub", sub_parts)):
        if not parts:
            continue
        rows = {key: squash(group, suppress) for key, group in parts.items()}
        suffix = "" if scope == "full" else "_sub"
        baseline = data / "paired_dense_teacher" / f"{day}{suffix}_calls.npz"
        with np.load(audit.ordinary(baseline), allow_pickle=False) as z:
            expected = z["ordinary"]
        receipt[scope] = {"mean_verified": assert_archive(rows["mean"], expected)}
        rows["mean"] = expected
        if day not in EARLY and scope == "full":
            saved = data / "dense_polar_channels" / f"{day}_seeds_calls.npz"
            with np.load(audit.ordinary(saved), allow_pickle=False) as z:
                for seed in SEEDS:
                    receipt[scope][f"seed_{seed}_verified"] = assert_archive(rows[f"seed_{seed}"], z[f"aligned_{seed}"])
        receipt[scope]["fixed_shift_support"] = add_fixed(rows["mean"], rows, local_data)
        outputs.update({f"{scope}_{key}": arr for key, arr in rows.items()})
        receipt[scope]["candidates"] = {key: len(arr) for key, arr in rows.items()}
    return outputs, receipt


def run(data, project, scratch, dates, device):
    sys.path.insert(0, str(project / "ossdd_dense_detector"))
    from dense import CenterModel, peak_indices, suppress

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if device == "cpu":
        torch.set_num_threads(4)
    models = [model(data, seed, CenterModel, device) for seed in SEEDS]
    scratch.mkdir(exist_ok=True)
    for day in dates:
        values, receipt = date(data, project, day, models, device, peak_indices, suppress)
        np.savez_compressed(scratch / f"{day}_scores.npz", **values)
        path = scratch / f"{day}_receipt.json"
        path.write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n", encoding="utf8")
        print(day, json.dumps(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("project", type=Path)
    p.add_argument("scratch", type=Path)
    p.add_argument("days", choices=DAYS, nargs="+")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    a = p.parse_args()
    run(a.data, a.project, a.scratch, a.days, a.device)

