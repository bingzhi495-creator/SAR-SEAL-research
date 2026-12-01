"""Fit a focused teacher and identical RD students with aligned or permuted dense targets."""
import argparse
import hashlib
from pathlib import Path
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
CONTROL = Path(os.environ.get("SAR_RD_DUAL_SOURCE_ROOT", HERE.parent / "dual_source_control"))
sys.path.insert(0, str(CONTROL))
import run as source

ARMS = ("ordinary", "aligned_teacher", "permuted_teacher", "focused_teacher")
HALO = source.C


def heat_loss(logits, target, mask):
    p = logits.sigmoid()
    pos = (target == 1) & mask
    negative = F.softplus(logits)*p.square()*(1-target)**4
    positive = F.softplus(-logits)*(1-p).square()*pos
    return ((negative*mask).sum()+positive.sum())/pos.sum().clamp_min(1)


def cropped(net, field):
    return net(field)[:, :, HALO:-HALO, HALO:-HALO]


def aux_targets(teacher, focus, mask, seed):
    # Teacher targets exist only on the registered training-window table.
    with torch.no_grad():
        fields = torch.cat([cropped(teacher, chunk).clamp(-8, 8) for chunk in focus.split(16)]).cpu().numpy()
    masks = mask.cpu().numpy()
    moved = np.zeros_like(fields)
    strong = np.zeros(masks.shape, dtype=bool)
    shuffled_strong = strong.copy()
    changed = 0
    strong_count = 0
    for j in range(len(fields)):
        keep = masks[j, 0]
        vals = fields[j, 0][keep]
        take = max(1, int(np.ceil(len(vals)/100)))
        priority = np.zeros(len(vals), dtype=bool)
        priority[np.argsort(-vals, kind="stable")[:take]] = True
        rng = np.random.default_rng(np.random.SeedSequence([seed, 207, j]))
        perm = rng.permutation(len(vals))
        strong[j, 0, keep] = priority
        moved[j, 0, keep] = vals[perm]
        shuffled_strong[j, 0, keep] = priority[perm]
        assert np.array_equal(np.sort(vals), np.sort(moved[j, 0, keep]))
        changed += int(np.count_nonzero(vals != vals[perm]))
        strong_count += int(priority.sum())
    tensor = lambda array: torch.from_numpy(array).to(mask.device)
    return {"aligned_teacher": (tensor(fields), tensor(strong)),
            "permuted_teacher": (tensor(moved), tensor(shuffled_strong))}, {
            "valid_early_grid_values": int(masks.sum()), "upper_one_percent_cells": strong_count,
            "permuted_values_different": changed, "within_window_histograms_exact": True}


def distill(logits, target, high, valid):
    error = F.smooth_l1_loss(logits, target, reduction="none")
    low = valid & ~high
    dims = (1, 2, 3)
    def means(group):
        return (error*group).sum(dims)/group.sum(dims).clamp_min(1)
    groups = high.flatten(1).any(dim=1).float()+low.flatten(1).any(dim=1).float()
    return ((means(high)+means(low))/groups.clamp_min(1)).mean()


def fit(net, inputs, ids, targets, masks, auxiliary=None):
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001)
    history = []
    net.train()
    for indices in ids:
        field = cropped(net, inputs[indices])
        primary = heat_loss(field, targets[indices], masks[indices])
        extra = (distill(field, auxiliary[0][indices], auxiliary[1][indices], masks[indices])
                 if auxiliary is not None else field.new_zeros(()))
        opt.zero_grad()
        (primary+extra).backward()
        opt.step()
        history.append((float(primary.detach()), float(extra.detach())))
    return {"first_eight_primary_aux": np.mean(history[:8], axis=0).tolist(),
            "last_eight_primary_aux": np.mean(history[-8:], axis=0).tolist()}


def train(data):
    source.adapt.gpu_setup()
    cache = data / HERE.name
    by_day = []
    for day in source.EARLY:
        with np.load(data / "dense_polar_channels" / f"{day}_patches.npz") as f:
            by_day.append({k: f[k] for k in ("vh","vv","target","mask")})
        by_day[-1]["focused"] = np.load(cache / f"focused_{day}.npy")
    counts = [((z["target"] == 1) & z["mask"]).sum((1,2)) for z in by_day]
    arrays = {k: torch.from_numpy(np.concatenate([z[k] for z in by_day])[:, None]).cuda()
              for k in by_day[0]}
    del by_day
    radar = torch.cat([arrays.pop("vh"), arrays.pop("vv")], dim=1)
    focused, target, mask = arrays["focused"], arrays["target"], arrays["mask"]
    fitted = {}
    support = {}
    for seed in source.SEEDS:
        ids = source.schedule(counts, seed)
        digest = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
        expected = source.get(CONTROL / "training.json")["fits"][f"position_{seed}"]
        assert expected["schedule_sha256"] == digest
        teacher, _ = source.init_model(data, "position", seed, torch)
        teacher = teacher.cuda()
        fitted[f"focused_teacher_{seed}"] = fit(teacher, focused, ids, target, mask)
        torch.save(teacher.state_dict(), cache / f"focused_teacher_{seed}.pt")
        aux, checked = aux_targets(teacher.eval(), focused, mask, seed)
        support[str(seed)] = dict(schedule_sha256=digest,
                                 ship_center_exposures=int(np.concatenate(counts)[ids].sum()), **checked)
        for arm in ARMS[:3]:
            _, model = source.init_model(data, "position", seed, torch)
            model = model.cuda()
            rec = fit(model, radar, ids, target, mask, aux.get(arm))
            state = model.cpu().state_dict()
            if arm == "ordinary":
                old = torch.load(data / "dense_polar_channels" / f"aligned_{seed}.pt",
                                 map_location="cpu", weights_only=True)
                rec["baseline_max_parameter_error"] = max(float((v-old[k]).abs().max()) for k,v in state.items())
                assert rec["baseline_max_parameter_error"] == 0
            torch.save(state, cache / f"{arm}_{seed}.pt")
            fitted[f"{arm}_{seed}"] = rec
    source.put(HERE / "training.json", dict(steps=96, batch=4, seeds=source.SEEDS, fits=fitted,
                                           supervision=support, device=torch.cuda.get_device_name()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    train(p.parse_args().data)
