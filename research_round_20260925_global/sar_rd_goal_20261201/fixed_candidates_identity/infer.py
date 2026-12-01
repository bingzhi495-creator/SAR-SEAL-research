"""Read the new class logits at every original benchmark peak without modifying its location."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dense_identity_heads"))
from network import load_trained

EARLY = ("20200719", "20200724")
LATER = ("20200824", "20200910")


def bank(data, day, external):
    source = "paired_rd_external_water" if external else "dense_polar_channels"
    key = "position" if external else "aligned"
    with np.load(data / source / f"{day}_calls.npz", allow_pickle=False) as saved:
        rows = saved[key]
    if not (np.isfinite(rows).all() and (np.diff(rows[:, 0]) <= 0).all()):
        raise ValueError("Nonfinite or unsorted baseline")
    coords = rows[:, 1:].astype(np.int64)
    if not np.array_equal(coords, rows[:, 1:]) or np.unique(coords, axis=0).shape != coords.shape:
        raise ValueError("Original grid centers must be unique integers")
    return rows, coords


def predict(data, day, device):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {label: [load_trained(data, label, seed, device=device).eval() for seed in (271, 619)]
              for label in ("true", "shuffled")}
    banks = {"full": bank(data, day, False)}
    if day in LATER:
        banks["external"] = bank(data, day, True)
    # At overlapping locations the field is evaluated only once.
    coords, inv = np.unique(np.concatenate([c for _, c in banks.values()]), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    tile, group = np.unique(coords // 512 * 512, axis=0, return_inverse=True)
    result = {key: np.full(len(coords), np.nan, dtype=np.float64) for key in models}
    for idx, (r, c) in enumerate(tile):
        at = np.flatnonzero(group == idx)
        with np.load(data / "dense_polar_channels" / day / f"{r}_{c}.npz", allow_pickle=False) as z:
            ar, ac = (coords[at] - z["offset"]).T
            sr, sc, h, w = z["core"]
            assert ((ar >= sr) & (ar < sr + h) & (ac >= sc) & (ac < sc + w)).all()
            assert z["domain"][ar, ac].all()
            inputs = torch.from_numpy(np.stack((z["vh"], z["vv"]))[None]).to(device)
        with torch.inference_mode():
            for label, pair in models.items():
                logits = np.stack([net(inputs)[1][0, 0].cpu().numpy()[ar, ac] for net in pair]).astype(np.float64)
                result[label][at] = -np.logaddexp(0., -logits).mean(axis=0)
    assert all(np.isfinite(scores).all() for scores in result.values())
    cache = data / HERE.name
    cache.mkdir(parents=True, exist_ok=True)
    start = 0
    for name, (rows, original_coords) in banks.items():
        indices = inv[start:start + len(rows)]
        start += len(rows)
        assert np.array_equal(coords[indices], original_coords)
        scores = {"baseline": rows[:, 0]}
        for label, field in result.items():
            scores[label + "_only"] = field[indices]
            scores[label + "_product"] = -np.logaddexp(0., -rows[:, 0]) + field[indices]
        # Arrays remain in the original bank order for paired diagnostic measurements.
        np.savez_compressed(cache / f"{day}_{name}.npz", coords=original_coords, **scores)
        print(day, name, len(rows), flush=True)
    assert start == len(inv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("days", nargs="+", choices=EARLY + LATER)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    for day in args.days:
        predict(args.data, day, args.device)
