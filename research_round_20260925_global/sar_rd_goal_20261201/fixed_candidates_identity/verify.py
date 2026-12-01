"""Verify bank preservation and recompute class scores from raw 17x17 neighborhoods on CPU."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dense_identity_heads"))
from network import load_trained


def run(data):
    torch.set_num_threads(1)
    models = {a: [load_trained(data, a, seed, device="cpu").eval() for seed in (271, 619)] for a in ("true", "shuffled")}
    checks = {}
    for day in ("20200719", "20200724", "20200824", "20200910"):
        for external in ((False, True) if day in ("20200824", "20200910") else (False,)):
            source, key, suffix = ("paired_rd_external_water", "position", "external") if external else ("dense_polar_channels", "aligned", "full")
            with np.load(data / source / (day + "_calls.npz")) as original:
                raw = original[key]
            with np.load(data / HERE.name / f"{day}_{suffix}.npz") as z:
                assert np.array_equal(z["coords"], raw[:, 1:]) and np.array_equal(z["baseline"], raw[:, 0])
                number = 0
                max_delta = 0.
                for j in np.linspace(0, len(raw)-1, 33, dtype=int):
                    score, row, col = raw[j]
                    row, col = int(row), int(col)
                    path = data / "dense_polar_channels" / day / f"{row//512*512}_{col//512*512}.npz"
                    with np.load(path) as tile:
                        a, b = np.array([row, col]) - tile["offset"]
                        h, w = tile["domain"].shape
                        if a < 8 or b < 8 or a + 8 >= h or b + 8 >= w:
                            continue
                        patch = np.stack([tile[name][a-8:a+9,b-8:b+9] for name in ("vh", "vv")])
                    with torch.inference_mode():
                        for tag, pair in models.items():
                            ps = [float(torch.sigmoid(net(torch.from_numpy(patch[None]))[1][0,0,8,8].double())) for net in pair]
                            expected = np.sqrt(np.prod(ps))
                            p_base = 1 / (1 + np.exp(-score))
                            for name, prob in (("_only", expected), ("_product", expected * p_base)):
                                delta = abs(float(z[tag + name][j]) - np.log(prob))
                                max_delta = max(max_delta, delta)
                    number += 1
                assert number >= 20 and max_delta <= 3e-5, (day, suffix, number, max_delta)
            checks[f"{day}_{suffix}"] = dict(all_rows_equal=len(raw), independent_cpu_patches=number, maximum_abs_logscore_error=max_delta)
    (HERE / "verification.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    run(p.parse_args().data)
