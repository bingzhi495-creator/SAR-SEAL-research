"""Calibrate and replay two predeclared blends of unchanged RD candidate scores."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train import prior, SCORE

BLENDS = {"half": .5, "three_quarters": .75}
ENDPOINTS = ("ordinary", "hard_tail")


def scan(data, day):
    parents = data / HERE.parent.name
    cache = data / HERE.name
    for suffix in (("",) if day in prior.EARLY else ("", "_sub")):
        filename = f"{day}{suffix}_calls.npz"
        with np.load(parents / filename, allow_pickle=False) as bank:
            scores = {k: bank[k] for k in ENDPOINTS}
        base, tail = (scores[k] for k in ENDPOINTS)
        base_order = np.lexsort((base[:, 2], base[:, 1]))
        tail_order = np.lexsort((tail[:, 2], tail[:, 1]))
        np.testing.assert_array_equal(base[base_order, 1:], tail[tail_order, 1:])
        aligned = tail[tail_order[np.argsort(base_order)], 0].astype("f8")
        delta = aligned - base[:, 0]
        for name, weight in BLENDS.items():
            value = base[:, 0] + weight * delta
            rank = np.argsort(-value, kind="stable")
            scores[name] = np.column_stack((value[rank], base[rank, 1:]))
        np.savez_compressed(cache / filename, **scores)
    previous = prior.get(HERE.parent / f"scan_{day}.json")
    prior.put(f"scan_{day}.json", dict(previous, fixed_blend_weights=BLENDS))


def run(data, stage):
    prior.HERE = SCORE.HERE = HERE
    (data / HERE.name).mkdir(exist_ok=True)
    lock = HERE / "thresholds.json"
    if stage == "calibrate":
        for day in prior.EARLY:
            scan(data, day)
        SCORE.calibrate(data)
        before = prior.get(HERE.parent / "thresholds.json")["locks"]
        after = prior.get(lock)["locks"]
        assert all(before[k] == after[k] for k in ENDPOINTS)
    else:
        digest = hashlib.sha256(lock.read_bytes()).digest()
        for day in prior.LATER:
            scan(data, day)
        SCORE.evaluate(data)
        assert digest == hashlib.sha256(lock.read_bytes()).digest()
        parent = prior.get(HERE.parent / "pooled.json")
        verified = prior.get(HERE / "pooled.json")
        for scope in parent:
            for k in ENDPOINTS:
                assert parent[scope]["models"][k] == verified[scope]["models"][k]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("calibrate", "evaluate"))
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    run(args.data, args.stage)
