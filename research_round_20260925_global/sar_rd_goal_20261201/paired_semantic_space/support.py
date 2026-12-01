"""Fixed-window support ablation for within-class instance retrieval; no fitting."""
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import torch
from fit import ARMS, HERE, SEEDS, Encoder, encode, retrieve, save, windows


def transform(x, mask):
    if mask.all():
        return x
    out = np.zeros_like(x)
    out[:, mask] = (rankdata(x[:, mask], axis=1, method="average") - .5) * (2 / mask.sum()) - 1
    return out


def support(n=32):
    full = np.ones((n, n), dtype=bool)
    center = np.zeros_like(full)
    center[12:20, 12:20] = True
    masks = dict(full=full, center=center, outside=~center)
    for i, (r, c) in enumerate([(0, 0), (0, 24), (24, 0), (24, 24)]):
        mask = np.zeros_like(full)
        mask[r:r+8, c:c+8] = True
        masks[f"corner{i}"] = mask
    return masks


def main(data):
    import json
    torch.set_num_threads(2)
    previous = json.loads((HERE / "window_results.json").read_text())
    all_rows = {}
    for day in ("20200824", "20200910"):
        arr = windows(day)
        all_rows[day] = {}
        for mode, mask in support().items():
            x, y = [transform(arr[k], mask) for k in ("rd", "focused")]
            rows = {}
            for arm in ARMS:
                results = []
                for seed in SEEDS:
                    model = Encoder()
                    model.load_state_dict(torch.load(data / HERE.name / f"{arm}_{seed}.pt",
                                          map_location="cpu", weights_only=True))
                    model.eval()
                    _, a = encode(model, x)
                    _, b = encode(model, y)
                    rec = retrieve(a @ b.T, arr["y"], True)
                    if mode == "full":
                        assert rec == previous["seeds"][str(seed)][arm]["by_day"][day]["within_class"]
                    results.append(rec)
                rows[arm] = dict(top1_by_seed=[v["top1"] for v in results], chance=rec["chance"])
            all_rows[day][mode] = rows
    save(HERE / "support_results.json", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    main(p.parse_args().data)
