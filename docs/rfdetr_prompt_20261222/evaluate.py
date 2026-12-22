"""COCO mask AP and optional paired uncertainty on original HRSID JPG annotations.

Example: python -I -B -X utf8 evaluate.py --gt train2017.json --split val
    --directory predictions --names ref prompt --base ref --draws 1000 --out compare.json

One JSONL per arm, one {"image_id": int, "coco": [...]} record per image,
including empty records. The file order breaks ties within an image.
GT annotation IDs and areas are deliberately retained without modification.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
import math
import os
from pathlib import Path
import platform

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# Source hashes: project HRSID_LOCAL_JPG_METADATA_AND_VERSION_BOUNDARY_20261015.md.
# VAL: original names in RSI4EO/tasks/hrsid-full/splits/val.txt (first column).
# DEV: original DEV705 image IDs recovered from the verified prior prediction roster.
JPG_TRAIN = "b475bd3842b1a26f8f41a90d54406b633a0a8dce0afb2feb5b5a7ea3d77030b0"
JPG_TEST = "ca2ec30f30e377aa1667892d0fd69ccb912c09446484478d938525393ea1de7e"
SPLITS = {
    "val": (552, 1912, 20, "30d98fd52872d87b113b6a9ce663132bc7ed67b9fd0b7656754578da3570d42d"),
    "dev": (705, 1782, 28, "c1d4c9ff9897f74c138244f70cdef70ef16f99ca72c95767c49c4a38fd11212a"),
    "test": (1962, 5922, 136, "6196c0253d195845f80773c5bfc6bb77ad888bb1553cd5df39d8012c167a13ed"),
}
PREFIXES = {
    "val": (3, 7, 17, 30, 31, 32, 36, 37, 50, 77, 82, 85, 98, 101, 104, 106, 110, 119, 128, 134),
    "dev": (5, 8, 9, 12, 13, 19, 21, 29, 40, 45, 52, 58, 61, 70, 73, 75, 79, 80,
            89, 90, 99, 104, 118, 123, 124, 130, 132, 134),
}
SEED = 20261222
PAIRED = ("AP", "AP50", "AP75")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def ground_truth(path, split):
    expected = JPG_TEST if split == "test" else JPG_TRAIN
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "Wrong original HRSID JPG annotations for " + split)
    db = json.loads(raw)
    images, anns = db["images"], db["annotations"]
    ids = {im["id"] for im in images}
    expect = (1962, 5922) if split == "test" else (3642, 11047)
    require((len(images), len(anns)) == expect and len(ids) == len(images)
            and len({r["id"] for r in anns}) == len(anns)
            and len({r["file_name"] for r in images}) == len(images)
            and [c["id"] for c in db["categories"]] == [1]
            and all(im["width"] == im["height"] == 800 for im in images)
            and all(t["category_id"] == 1 and t["image_id"] in ids
                    and not t["iscrowd"] and t["segmentation"] for t in anns),
            "Unexpected HRSID annotation structure")
    if split != "test":
        keep = {"P%04d" % i for i in PREFIXES[split]}
        images = [im for im in images if im["file_name"].split("_")[0] in keep]
        ids = {im["id"] for im in images}
        anns = [t for t in anns if t["image_id"] in ids]
    names = sorted(im["file_name"] for im in images)
    names_sha = sha256("\n".join(names).encode()).hexdigest()
    sources = {im["id"]: im["file_name"].split("_")[0] for im in images}
    index = {p: i for i, p in enumerate(sorted(set(sources.values())))}
    groups = {iid: index[p] for iid, p in sources.items()}
    require((len(ids), len(anns), len(index), names_sha) == SPLITS[split], "Split roster mismatch")
    return dict(db, images=images, annotations=anns), groups


@lru_cache(maxsize=8192)
def check_rle(s):
    # Avoid sending incomplete or oversized compressed runs to the native decoder.
    total = value = shift = n = 0
    prev2 = prev = 0
    for c in s:
        code = ord(c) - 48
        require(0 <= code <= 63 and shift <= 25, "Bad compressed RLE")
        value |= (code & 31) << shift
        shift += 5
        if code & 32:
            continue
        if code & 16:
            value -= 1 << shift
        run = value + (prev2 if n >= 3 else 0)
        total += run
        require(run >= 0 and total <= 640000, "Invalid RLE length")
        prev2, prev = prev, run
        n += 1
        shift = value = 0
    require(shift == 0 and total == 640000, "Incomplete RLE mask")


def unique(items):
    d = dict(items)
    require(len(items) == len(d), "Repeated field in JSON")
    return d


def read_detections(path, groups, expected):
    rows = []
    seen = set()
    h = sha256()
    empty = unsorted = 0
    with path.open("rb") as f:
        for line in f:
            h.update(line)
            r = json.loads(line, object_pairs_hook=unique)
            iid, det = r["image_id"], r["coco"]
            require(type(iid) is int and iid in groups and iid not in seen,
                    "Unknown or duplicate image in " + path.name)
            require(type(det) is list and len(det) <= 100, "Invalid list or COCO limit exceeded")
            seen.add(iid)
            empty += int(not det)
            for t in det:
                mask, score = t["segmentation"], t["score"]
                require(type(t["image_id"]) is int and t["image_id"] == iid
                        and type(t["category_id"]) is int and t["category_id"] == 1
                        and type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1,
                        "Invalid prediction ID, category or probability")
                require(isinstance(mask, dict) and mask["size"] == [800, 800]
                        and isinstance(mask["counts"], str), "Expected 800x800 compressed COCO RLE")
                check_rle(mask["counts"])
                # Strip optional bbox/area fields so loadRes always uses mask area.
                rows.append(dict(image_id=iid, category_id=1, score=score, segmentation=mask))
            unsorted += int(any(u["score"] < v["score"] for u, v in zip(det, det[1:])))
    require(h.hexdigest() == expected and seen == groups.keys(),
            "Changed file or missing image in " + path.name)
    return rows, empty, unsorted


def ap_draws(flags, src, weights, den):
    """Stable TP endpoint method as in rfdetr_native_20261222/paired_test.py."""
    pos = np.flatnonzero(flags)
    if not len(pos):
        return np.zeros(len(weights))
    counts = np.zeros((len(pos), weights.shape[1]), dtype=np.float64)
    starts = np.r_[-1, pos[:-1]] + 1
    np.add.at(counts, (np.repeat(np.arange(len(pos)), pos - starts + 1), src[:pos[-1] + 1]), 1)
    cumulative = counts.cumsum(axis=0).T
    grid = np.linspace(0, 1, 101)
    result = []
    for first in range(0, len(weights), 128):
        w = weights[first:first + 128]
        total = w @ cumulative
        reps = w[:, src[pos]]
        true = reps.cumsum(axis=1)
        prec = np.divide(true, total, out=np.zeros_like(total), where=reps > 0)
        env = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
        for r, p in zip(true / den[first:first + len(w), None], env):
            ix = np.searchsorted(r, grid, side="left")
            result.append(p[ix[ix < len(p)]].sum() * 100 / 101)
    return np.array(result)


def resample(ev, groups, weights, den, metrics):
    parts = [row for row in ev.evalImgs if row is not None and row["aRng"] == ev.params.areaRng[0]]
    require(not any(np.any(r["dtIgnore"]) or np.any(r["gtIgnore"]) for r in parts),
            "Unexpected ignored examples")
    order = np.argsort(-np.concatenate([r["dtScores"] for r in parts]), kind="stable")
    src = np.concatenate([np.full(len(r["dtScores"]), groups[r["image_id"]], np.int32)
                          for r in parts])[order]
    hits = np.concatenate([r["dtMatches"] > 0 for r in parts], axis=1)[:, order]
    curve = np.array([ap_draws(row, src, weights, den) for row in hits]).T
    require(np.max(abs(curve[0] - ev.eval["precision"][:, :, 0, 0, -1].mean(1) * 100)) < 1e-9,
            "COCO threshold cross-check failed")
    values = np.column_stack([curve.mean(axis=1), curve[:, 0], curve[:, 5]])
    require(all(abs(values[0, i] - metrics[k]) < 1e-9 for i, k in enumerate(PAIRED)),
            "Unweighted AP differs from COCO")
    return values


def initialize(db, groups, weights, den):
    global _inputs
    _inputs = db, groups, weights, den


def score(job):
    name, path, expected = job
    gt, groups, weights, den = _inputs
    rows, empty, unsorted = read_detections(path, groups, expected)
    with redirect_stdout(StringIO()):
        db = COCO()
        db.dataset = deepcopy(gt)
        db.createIndex()
        if rows:
            dt = db.loadRes(rows)
        else:
            dt = COCO()
            dt.dataset = dict(gt, annotations=[])
            dt.createIndex()
        ev = COCOeval(db, dt, "segm")
        ev.params.catIds = [1]
        ev.params.imgIds = sorted(groups)
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    metrics = dict(zip(("AP", "AP50", "AP75", "APs", "APm", "APl"), ev.stats[:6]))
    metrics["AR100"] = ev.stats[8]
    for i in (90, 95):
        values = ev.eval["precision"][np.isclose(ev.params.iouThrs, i / 100), :, 0, 0, -1]
        metrics["AP" + str(i)] = values[values >= 0].mean()
    require(all(np.isfinite(v) and 0 <= v <= 1 + 1e-12 for v in metrics.values()),
            "Missing or non-finite COCO metric")
    metrics = {k: float(v) * 100 for k, v in metrics.items()}
    record = dict(metrics=metrics, sha256=expected, detections=len(rows),
                  empty_images=empty, unsorted_images=unsorted)
    samples = resample(ev, groups, weights, den, metrics) if weights is not None else None
    print(name, "AP=%.9f" % metrics["AP"], flush=True)
    return name, record, samples


def run(a):
    require(a.workers > 0 and a.draws >= 0, "Use positive workers and nonnegative draws")
    require(not a.out.exists(), "Choose a new output file")
    files = {p.stem: p for p in sorted(a.directory.glob("*.jsonl")) if p.is_file()}
    names = list(files) if a.names is None else a.names
    require(names and len(set(names)) == len(names) and all(n in files for n in names),
            "Missing or repeated prediction name")
    require(not a.draws or a.base in names, "Include --base in the evaluated files")
    jobs = [(name, files[name], digest(files[name])) for name in names]
    gt, groups = ground_truth(a.gt, a.split)
    n = len(set(groups.values()))
    report = dict(split=a.split, images=len(groups), annotations=len(gt["annotations"]), groups=n,
                  gt_sha256=JPG_TEST if a.split == "test" else JPG_TRAIN,
                  sorted_names_sha256=SPLITS[a.split][3], scoring_sha256=digest(Path(__file__)),
                  metric="COCO segm", units="percent", max_dets=[1, 10, 100],
                  python=platform.python_version(), pycocotools=version("pycocotools"), numpy=np.__version__,
                  base=a.base if a.base in names else None, draws=a.draws)
    weights = den = None
    if a.draws:
        rng = np.random.default_rng(SEED)
        weights = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=a.draws)])
        den = weights @ np.bincount([groups[t["image_id"]] for t in gt["annotations"]], minlength=n)
        require(den[0] == report["annotations"] and den.min() > 0, "Invalid bootstrap denominator")
        report.update(seed=SEED, weights_sha256=sha256(weights.astype("<i4").tobytes()).hexdigest(),
                      interval="Paired 95% percentile, candidate minus base in points. "
                               "Resample filename prefixes with replacement for fixed predictions.")
    args = (gt, groups, weights, den)
    if min(a.workers, len(jobs)) == 1:
        initialize(*args)
        results = list(map(score, jobs))
    else:
        with ProcessPoolExecutor(min(a.workers, len(jobs)), initializer=initialize, initargs=args) as pool:
            results = list(pool.map(score, jobs))
    report["results"] = {name: record for name, record, _ in results}
    if a.draws:
        ref = next(arr for name, _, arr in results if name == a.base)
        for name, record, arr in results:
            changes = arr - ref
            lo, hi = np.quantile(changes[1:], [.025, .975], axis=0)
            record["vs_base"] = {k: dict(delta=float(changes[0, j]), lo=float(lo[j]), hi=float(hi[j]))
                                 for j, k in enumerate(PAIRED)}
    require(all(digest(p) == value for _, p, value in jobs) and digest(a.gt) == report["gt_sha256"],
            "Input changed during evaluation")
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        f.write(output + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("gt", "directory", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--split", choices=tuple(SPLITS), required=True)
    parser.add_argument("--base", default="ref")
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--draws", type=int, default=0)
    run(parser.parse_args())
