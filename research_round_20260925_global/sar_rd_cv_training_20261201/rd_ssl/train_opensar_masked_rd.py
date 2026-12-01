"""Run the Maya4 masked-RD objective on two fresh OpenSAR acquisitions."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from train_masked_rd import (BATCH, LEARNING_RATE, SEED, STEPS, STRIDE, STRIPE,
                             TEST_STARTS, WINDOW, MaskedRDNet, inputs, rd_tiles, score)


REVISION = "e90a0c0465cfb8484b4f356ef968d976054f453a"
TRAIN_IDS = (1778, 1779, 1781)
HOLDOUT_IDS = (2024, 2025, 2027)
TRAIN_SCENE = "20200407t052956-20200407t053029-032017-03b2e2"
HOLDOUT_SCENE = "20200503t051344-20200503t051416-032396-03c03f"


def load_patches(root, split, scene_id, patch_ids):
    patches = []
    for patch_id in patch_ids:
        paths = list((root / split).glob(f"*{scene_id}*-VD_{patch_id}_rescaled.npy"))
        if len(paths) != 1:
            raise ValueError(f"Expected exactly one {split} patch for {scene_id}, ID {patch_id}: {paths}")
        rc = np.load(paths[0], allow_pickle=False)
        if (rc.ndim != 2 or rc.shape[1] != 512 or not np.iscomplexobj(rc)
                or not np.isfinite(rc).all() or not np.any(rc)):
            raise ValueError(f"Invalid RC array for {split} ID {patch_id}: {rc.shape} {rc.dtype}")
        patches.append(torch.from_numpy(rd_tiles(rc)).unsqueeze(1))
    return patches


def batched_score(model, tiles, db_scale, profile=None):
    batches = tiles.split(32)
    scores = [score(model, batch, db_scale, profile) for batch in batches]
    weights = np.array([len(batch) for batch in batches])
    totals = {}
    for name in scores[0]:
        metrics = [batch[name] for batch in scores]
        totals[name] = {
            "mae_db": float(np.average([m["mae_db"] for m in metrics], weights=weights)),
            "rmse_db": float(np.sqrt(np.average([m["rmse_db"] ** 2 for m in metrics], weights=weights))),
            "mae_by_mask_start_db": {
                str(start): float(np.average([m["mae_by_mask_start_db"][str(start)] for m in metrics],
                                            weights=weights))
                for start in TEST_STARTS
            },
        }
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intake-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED + 1)
    train_patches = load_patches(args.intake_dir, "train", TRAIN_SCENE, TRAIN_IDS)
    holdout_patches = load_patches(args.intake_dir, "val", HOLDOUT_SCENE, HOLDOUT_IDS)
    train, holdout = torch.cat(train_patches), torch.cat(holdout_patches)
    center = float(train.median())
    scale = float((train - center).abs().median()) * 1.4826
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate training log-power scale")
    train, holdout = (train - center) / scale, (holdout - center) / scale
    model = MaskedRDNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    losses = []
    for step in range(STEPS):
        selection = torch.randint(len(train), (BATCH,), generator=rng)
        starts = torch.randint(4, WINDOW - STRIPE - 3, (BATCH,), generator=rng)
        batch = train[selection]
        mask, _, observed, interpolated = inputs(batch, starts)
        optimizer.zero_grad(set_to_none=True)
        loss = (model(observed, mask, interpolated) - batch)[mask].abs().mean()
        if not loss.isfinite():
            raise RuntimeError(f"Nonfinite training loss at update {step + 1}")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()) * scale)

    model.eval()
    profile = train.permute(2, 0, 1, 3).reshape(WINDOW, -1).median(dim=1).values
    holdout_scores = batched_score(model, holdout, scale, profile[None, None, :, None])
    result = {
        "status": "completed_one_acquisition_held_out",
        "dataset_revision": REVISION,
        "vessel_labels_used": False, "vessel_detector_updates": 0,
        "train_acquisition": TRAIN_SCENE, "train_patch_ids": TRAIN_IDS,
        "holdout_acquisition": HOLDOUT_SCENE, "holdout_patch_ids": HOLDOUT_IDS,
        "train_tiles_per_patch": [len(patch) for patch in train_patches],
        "holdout_tiles_per_patch": [len(patch) for patch in holdout_patches],
        "rd_window_pulses": WINDOW, "rd_step_pulses": STRIDE, "range_tile_bins": WINDOW,
        "mask_frequency_bins": STRIPE, "holdout_mask_starts": TEST_STARTS,
        "train_tiles": len(train), "holdout_tiles": len(holdout),
        "holdout_masked_tiles": len(holdout) * len(TEST_STARTS),
        "holdout_masked_cells": len(holdout) * len(TEST_STARTS) * STRIPE * WINDOW,
        "power_scale_db_center_train": center, "power_scale_db_train": scale,
        "cpu_threads": 4, "seed": SEED, "steps": STEPS, "batch_size": BATCH,
        "optimizer": "AdamW", "lr": LEARNING_RATE, "weight_decay": 0.0001,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "loss_first_ten_mean_db": float(np.mean(losses[:10])),
        "loss_last_ten_mean_db": float(np.mean(losses[-10:])),
        "holdout": holdout_scores,
        "torch": str(torch.__version__), "numpy": np.__version__,
        "wall_seconds": time.perf_counter() - started,
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    print(json.dumps({"steps": STEPS, "holdout": holdout_scores}, indent=2))


if __name__ == "__main__":
    main()
