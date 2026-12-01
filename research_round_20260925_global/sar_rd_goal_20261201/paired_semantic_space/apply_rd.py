"""Re-score complete public RD windows; keep each original candidate in each bank."""
import argparse
from pathlib import Path
import numpy as np
import torch
from fit import ARMS, SEEDS, HERE, Encoder, encode

DATES = ("20200719", "20200724", "20200824", "20200910")


def main(data):
    torch.set_num_threads(2)
    cache = data / HERE.name
    original = data / "focused_identity_full_sea"
    for day in DATES:
        with np.load(original / f"{day}_vh_rank.npz") as z:
            coords, valid, x = z["coords"], z["valid"], z["rank"]
        lookup = {tuple(c): i for i, c in enumerate(coords)}
        assert len(lookup) == len(coords) and x.shape == (valid.sum(), 32, 32)
        probabilities = {}
        for arm in ARMS:
            seeds = []
            for seed in SEEDS:
                model = Encoder()
                model.load_state_dict(torch.load(cache / f"{arm}_{seed}.pt", weights_only=True,
                                                  map_location="cpu"))
                p, _ = encode(model.eval(), x)
                seeds.append(p)
            q = np.full(len(coords), np.nan)
            q[valid] = np.mean(seeds, axis=0)
            assert np.all((q[valid] > 0) & (q[valid] < 1))
            probabilities[arm] = q
        banks = ("full", "external") if day in DATES[-2:] else ("full",)
        for bank in banks:
            with np.load(original / f"{day}_vh_{bank}.npz") as z:
                local, complete, base = z["coords"], z["complete"], z["baseline"]
            ix = np.array([lookup[tuple(c)] for c in local])
            assert np.array_equal(coords[ix], local) and np.array_equal(valid[ix], complete)
            fields = {"baseline": base}
            log_base = -np.logaddexp(0., -base)
            for arm, q in probabilities.items():
                s = log_base.copy()
                s[complete] += .25 * np.log(2 * q[ix[complete]])
                assert np.array_equal(s[~complete], log_base[~complete])
                fields[arm] = s
            np.savez_compressed(cache / f"{day}_{bank}.npz", coords=local, complete=complete, **fields)
        print(day, len(x), len(coords), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    main(p.parse_args().data)
