"""Learn log-power of hidden Doppler bands from public Maya4 RC signals."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


WINDOW = 64
STRIDE = 32
STRIPE = 8
SENSOR_ROW = 87
TRAIN_BLOCKS = (20, 40, 60)
TEST_BLOCK = 80
TEST_STARTS = (8, 28, 48)
SEED = 17
STEPS = 40
BATCH = 8
LEARNING_RATE = 0.002


def rd_tiles(rc):
    """Return separate tiles, indexed by slow-time window then range tile."""
    hann = np.hanning(WINDOW)[:, None]
    windows = [rc[start:start + WINDOW] * hann
               for start in range(0, rc.shape[0] - WINDOW + 1, STRIDE)]
    spectrum = np.fft.fftshift(np.fft.fft(windows, axis=1, norm="ortho"), axes=1)
    log_power = 10 * np.log10(np.abs(spectrum) ** 2 + 1e-12)
    tiles = [window[:, start:start + WINDOW] for window in log_power
             for start in range(0, rc.shape[1] - WINDOW + 1, WINDOW)]
    return np.asarray(tiles, dtype=np.float32)


def stripe_masks(starts):
    start = torch.as_tensor(starts)[:, None, None, None]
    rows = torch.arange(WINDOW)[None, None, :, None]
    return ((rows >= start) & (rows < start + STRIPE)).expand(-1, 1, WINDOW, WINDOW)


def baselines(tiles, starts, mask):
    starts = torch.as_tensor(starts)
    batch = torch.arange(len(tiles))
    rows = torch.arange(WINDOW)[None, :, None]
    alpha = ((rows - starts[:, None, None] + 1) / (STRIPE + 1)).clamp(0, 1)
    left = tiles[batch, 0, starts - 1, :]
    right = tiles[batch, 0, starts + STRIPE, :]
    line = torch.lerp(left[:, None, :], right[:, None, :], alpha).unsqueeze(1)
    offsets = torch.arange(4)
    left = tiles[batch[:, None], 0, starts[:, None] - 1 - offsets, :].median(dim=1).values
    right = tiles[batch[:, None], 0, starts[:, None] + STRIPE + offsets, :].median(dim=1).values
    robust_line = torch.lerp(left[:, None, :], right[:, None, :], alpha).unsqueeze(1)
    visible_median = tiles.masked_fill(mask, float("nan")).nanmedian(dim=2, keepdim=True).values
    median = visible_median.expand_as(tiles)
    return {"linear": line, "robust_linear": robust_line, "visible_range_median": median}


class MaskedRDNet(nn.Module):
    """Compact U-Net-style encoder and decoder with a full-resolution skip."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.GELU())
        self.encode = nn.Sequential(
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=4, dilation=4), nn.GELU(),
        )
        self.decode = nn.Sequential(nn.Conv2d(40, 16, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(16, 1, 3, padding=1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, observed, mask, interpolation):
        full = self.stem(torch.cat((observed, mask, interpolation), dim=1))
        compressed = self.encode(full)
        expanded = F.interpolate(compressed, size=full.shape[-2:], mode="bilinear", align_corners=False)
        return interpolation + self.decode(torch.cat((full, expanded), dim=1))


def inputs(tiles, starts):
    mask = stripe_masks(starts)
    references = baselines(tiles, starts, mask)
    observed = tiles.masked_fill(mask, 0)
    interpolated = torch.where(mask, references["robust_linear"], tiles)
    return mask, references, observed, interpolated


def train_profile_baseline(train_profile, tiles, mask):
    residual = tiles - train_profile
    offset = residual.masked_fill(mask, float("nan")).nanmedian(dim=2, keepdim=True).values
    return train_profile + offset


def score(model, tiles, db_scale, train_profile=None):
    repeated = tiles.repeat_interleave(len(TEST_STARTS), dim=0)
    starts = torch.tensor(TEST_STARTS).repeat(len(tiles))
    with torch.no_grad():
        mask, all_refs, observed, interpolated = inputs(repeated, starts)
        predictions = {"cnn": model(observed, mask, interpolated)}
        if train_profile is not None:
            predictions.update(all_refs)
            predictions['train_frequency_profile'] = train_profile_baseline(train_profile, repeated, mask)
        scores = {}
        for name, predicted in predictions.items():
            errors = (predicted - repeated)[mask].reshape(len(starts), STRIPE * WINDOW) * db_scale
            scores[name] = {
                "mae_db": float(errors.abs().mean()),
                "rmse_db": float(errors.square().mean().sqrt()),
                "mae_by_mask_start_db": {
                    str(start): float(errors[starts == start].abs().mean()) for start in TEST_STARTS
                },
            }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights-local", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.pilot_dir.resolve()))
    from run_maya4_probe import decode_copy_chunk, PRODUCT

    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED + 1)
    header = json.loads((args.pilot_dir / "rc.json").read_text(encoding="utf-8"))
    blocks = {column: torch.from_numpy(rd_tiles(decode_copy_chunk(
        args.pilot_dir / f"rc_{SENSOR_ROW}_{column}.chunk", header))).unsqueeze(1)
        for column in (*TRAIN_BLOCKS, TEST_BLOCK)}
    train = torch.cat([blocks[column] for column in TRAIN_BLOCKS])
    test = blocks[TEST_BLOCK]
    center = float(train.median())
    scale = float((train - center).abs().median()) * 1.4826
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate training log-power scale")
    train, test = (train - center) / scale, (test - center) / scale

    model = MaskedRDNet()
    initial = score(model, test, scale)["cnn"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    losses = []
    model.train()
    for step in range(STEPS):
        selection = torch.randint(len(train), (BATCH,), generator=rng)
        starts = torch.randint(4, WINDOW - STRIPE - 3, (BATCH,), generator=rng)
        batch = train[selection]
        mask, _, observed, interpolated = inputs(batch, starts)
        optimizer.zero_grad(set_to_none=True)
        pred = model(observed, mask, interpolated)
        loss = (pred - batch)[mask].abs().mean()
        if not loss.isfinite():
            raise RuntimeError(f"Nonfinite training loss at update {step + 1}")
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()) * scale)

    model.eval()
    profile = train.permute(2, 0, 1, 3).reshape(WINDOW, -1).median(dim=1).values
    final = score(model, test, scale, profile[None, None, :, None])
    if args.weights_local:
        torch.save({"model": model.state_dict(), "train_center_db": center, "train_scale_db": scale},
                   args.weights_local)
    result = {
        "status": "completed_single_acquisition_pretraining_smoke",
        "vessel_labels_used": False, "vessel_detector_updates": 0,
        "product": PRODUCT, "azimuth_block": SENSOR_ROW,
        "train_range_blocks": TRAIN_BLOCKS, "heldout_range_block": TEST_BLOCK,
        "rd_window_pulses": WINDOW, "rd_step_pulses": STRIDE, "range_tile_bins": WINDOW,
        "mask_frequency_bins": STRIPE, "test_mask_starts": TEST_STARTS,
        "n_train_tiles": len(train), "n_heldout_tiles": len(test),
        "n_heldout_masked_tiles": len(test) * len(TEST_STARTS),
        "n_heldout_masked_cells": len(test) * len(TEST_STARTS) * STRIPE * WINDOW,
        "power_scale_db_center_train": center, "power_scale_db_train": scale,
        "cpu_threads": 4, "seed": SEED, "steps": STEPS, "batch_size": BATCH,
        "optimizer": "AdamW", "lr": LEARNING_RATE, "weight_decay": 1e-4,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "loss_first_ten_mean_db": float(np.mean(losses[:10])),
        "loss_last_ten_mean_db": float(np.mean(losses[-10:])),
        'additional_control': 'Train-set per-frequency medians with offset from visible test cells',
        "heldout_init": initial, "heldout": final,
        "torch": str(torch.__version__), "numpy": np.__version__,
        "wall_seconds": time.perf_counter() - started,
    }
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    print(json.dumps({"steps": STEPS, "heldout": final}, indent=2))


if __name__ == "__main__":
    main()
