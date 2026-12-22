"""CPU-only DEV705 mask scoring for completed RF-DETR native exports.

python score.py --root ROOT --directory DIR --workers 4 --out scores.json --names base head
python score.py --root ROOT --directory DIR --out paired.json \
    --compare 5202 base2 head2 --compare 5203 base3 head3 --draws 1000

Names refer to directories under DIR, or to individual native JSONL files.
Both seeds share every bootstrap draw of image filename prefixes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

DOCS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCS / "rfdetr_geofield_20261221/real"))
import metrics as m
sys.path.insert(0, str(DOCS / "rfdetr_ops_20261222"))
from paired import ap

PAIRED_METRICS = ("AP", "AP50", "AP75")


def initialize(root, draws, seed):
    global gt, groups, sizes, weights, denominator
    gt, groups = m.ground_truth(root, "dev")
    sizes = {i["id"]: [i["height"], i["width"]] for i in gt["images"]}
    m.require(len(sizes) == 705 and sizes.keys() == groups.keys(), "Invalid DEV705 roster")
    weights = None
    if draws:
        # The first row reproduces ordinary COCO. Each subsequent row is a
        # single resampling of all source groups, shared by all model exports.
        n = len(set(groups.values()))
        rng = np.random.default_rng(seed)
        weights = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=draws)])
        counts = np.bincount([groups[d["image_id"]] for d in gt["annotations"]], minlength=n)
        denominator = weights @ counts
        m.require((denominator > 0).all(), "Bootstrap sample without annotations")


def evaluate(task):
    name, path = task
    start = perf_counter()
    rows, digest = m.predictions(path, sizes)
    # predictions checks the full roster and unique ascending ranks 1..100.
    m.require(rows and all(type(rank) is int for _, rank in rows), f"Invalid ranks for {name}")
    info = dict(sha256=digest, detections=len(rows))
    if weights is None:
        info["metrics"], _ = m.coco_score(gt, rows)
        value = info["metrics"]["AP"]
    else:
        del rows
        info["samples"] = ap(path, gt, groups, weights, denominator)
        # paired.ap reads the file itself, so protect the validated identity.
        m.require(sha256(path.read_bytes()).hexdigest() == digest, f"Changed export {name}")
        info["groups"] = weights.shape[1]
        info["images"] = len(sizes)
        info["annotations"] = len(gt["annotations"])
        value = info["samples"][0, 0]
    print(name, f"AP={value:.9f}", f"{perf_counter()-start:.2f}s", flush=True)
    return name, info


def select(directory, names=None, compare=None):
    if compare:
        names = list(dict.fromkeys(name for _, base, arm in compare for name in (base, arm)))
    elif names is None:
        names = sorted(d.name for d in directory.iterdir() if (d / m.STOCK).is_file())
    m.require(len(names) == len(set(names)), "Duplicate export name")
    tasks = []
    for name in names:
        path = directory / name
        if path.is_dir():
            path = path / m.STOCK
        if not path.is_file() and not compare:
            print(f"Skipping missing export {name}", file=sys.stderr, flush=True)
            continue
        m.require(path.is_file(), f"Missing paired export {name}")
        tasks.append((name, path))
    m.require(tasks, "No native prediction exports to score")
    return tasks


def intervals(values):
    lo, hi = np.quantile(values[1:], [.025, .975], axis=0)
    return {metric: dict(delta=float(values[0, i]), p025=float(lo[i]), p975=float(hi[i]))
            for i, metric in enumerate(PAIRED_METRICS)}


def paired_report(results, compare, draws, seed):
    first = next(iter(results.values()))
    report = {k: first[k] for k in ("images", "annotations", "groups")}
    report.update(draws=draws, seed=seed, metrics=PAIRED_METRICS,
                  method="Paired 95% percentile intervals over filename prefixes. "
                         "Candidate minus baseline in percentage points, conditional on fixed models. "
                         "Paired mean averages seed effects within each shared draw.",
                  inputs={}, fixed_score={}, difference={})
    effects = []
    for key, base, arm in compare:
        x, y = (results[name]["samples"] for name in (base, arm))
        report["inputs"][key] = {
            role: dict(sha256=results[name]["sha256"], detections=results[name]["detections"])
            for role, name in (("baseline", base), ("candidate", arm))}
        report["fixed_score"][key] = [x[0].tolist(), y[0].tolist()]
        effects.append(y - x)
        report["difference"][key] = intervals(effects[-1])
    if len(effects) > 1:
        report["difference"]["paired_mean"] = intervals(np.mean(effects, axis=0))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("root", "directory", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--names", nargs="+", help="Default: all immediate native export directories")
    mode.add_argument("--compare", nargs=3, action="append", metavar=("SEED", "BASE", "CANDIDATE"))
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261222, help="Bootstrap random seed")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.workers < 1 or a.draws < 1 or a.seed < 0:
        p.error("Use positive workers and draws, and a nonnegative seed")
    if a.compare:
        keys = [key for key, _, _ in a.compare]
        if len(set(keys)) != len(keys) or "paired_mean" in keys:
            p.error("Use distinct seed labels other than paired_mean")
    start = perf_counter()
    tasks = select(a.directory, a.names, a.compare)
    workers = min(a.workers, len(tasks))
    args = (a.root, a.draws if a.compare else 0, a.seed)
    if workers == 1:
        initialize(*args)
        results = dict(map(evaluate, tasks))
    else:
        with ProcessPoolExecutor(workers, initializer=initialize, initargs=args) as pool:
            results = dict(pool.map(evaluate, tasks))
    if a.compare:
        results = paired_report(results, a.compare, a.draws, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(tasks)} exports, {workers} workers, {perf_counter()-start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
