"""Independent file-level verification of a single completed HRSID JPG arm.

Default --split test requires the complete 1,962-image roster. Use --split val
only to check archived validation exports on the author's 552 images.
The private --export is a COCO detection array. Only --out is an aggregate.
"""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
import math
import os
from pathlib import Path
import platform
import re

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# Original JPG annotation SHA256, ordered-name set SHA256, image and annotation counts.
SPECS = {
    "test": ("ca2ec30f30e377aa1667892d0fd69ccb912c09446484478d938525393ea1de7e",
             "6196c0253d195845f80773c5bfc6bb77ad888bb1553cd5df39d8012c167a13ed", 1962, 5922),
    "val": ("b475bd3842b1a26f8f41a90d54406b633a0a8dce0afb2feb5b5a7ea3d77030b0",
            "30d98fd52872d87b113b6a9ce663132bc7ed67b9fd0b7656754578da3570d42d", 552, 1912),
}
VAL_PREFIXES = {"P%04d" % n for n in
                (3, 7, 17, 30, 31, 32, 36, 37, 50, 77, 82, 85, 98, 101, 104, 106, 110, 119, 128, 134)}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(items):
    data = dict(items)
    check(len(data) == len(items), "Duplicate JSON field")
    return data


def digest(path):
    with path.open("rb") as stream:
        state = sha256()
        for block in iter(lambda: stream.read(2 ** 20), b""):
            state.update(block)
    return state.hexdigest()


def validate_rle(rle):
    """Check the compressed COCO signed differences before native decoding."""
    check(type(rle) is dict and set(rle) == {"size", "counts"}
          and rle["size"] == [800, 800] and all(type(d) is int for d in rle["size"])
          and type(rle["counts"]) is str, "Expected a compressed 800 by 800 mask")
    runs = []
    total = value = shift = 0
    for ch in rle["counts"]:
        part = ord(ch) - 48
        check(0 <= part < 64 and shift <= 25, "Bad RLE character or overflow")
        value |= (part & 31) << shift
        shift += 5
        if part & 32:
            continue
        if part & 16:
            value -= 1 << shift
        if len(runs) > 2:
            value += runs[-2]
        total += value
        check(value >= 0 and total <= 800 * 800, "Run exceeds image")
        runs.append(value)
        value = shift = 0
    check(shift == 0 and total == 800 * 800, "Incomplete compressed mask")


def roster(gt, split):
    expected, names_sha, n_images, n_gt = SPECS[split]
    check(digest(gt) == expected, "Unexpected JPG annotation digest")
    db = COCO(str(gt))
    check(list(db.cats) == [1], "Expected one ship class")
    images = db.dataset["images"]
    if split == "val":
        check(len(images) == 3642 and len(db.dataset["annotations"]) == 11047,
              "Unexpected full training population")
        images = [im for im in images if im["file_name"].partition("_")[0] in VAL_PREFIXES]
    names = sorted(im["file_name"] for im in images)
    ids = {im["id"] for im in images}
    check(len(images) == len(ids) == len(set(names)) == n_images
          and sha256("\n".join(names).encode("utf-8")).hexdigest() == names_sha
          and all(im["height"] == im["width"] == 800 for im in images),
          "Incorrect JPG image population")
    ann = [x for x in db.dataset["annotations"] if x["image_id"] in ids]
    check(len(ann) == len({x["id"] for x in ann}) == n_gt
          and all(x["category_id"] == 1 and not x["iscrowd"] for x in ann),
          "Unexpected annotation population")
    return db, ids


def read_arm(path, expected, ids):
    state = sha256()
    rows = []
    seen = set()
    empty = 0
    with path.open("rb") as stream:
        for line in stream:
            state.update(line)
            batch = json.loads(line, object_pairs_hook=unique)
            iid, values = batch["image_id"], batch["coco"]
            check(type(iid) is int and iid in ids and iid not in seen,
                  "Missing, unexpected or duplicate image ID")
            seen.add(iid)
            check(type(values) is list and len(values) <= 100, "Invalid per-image detection list")
            empty += int(not values)
            for item in values:
                check(set(item) == {"category_id", "image_id", "segmentation", "score"}
                      and type(item["category_id"]) is int and item["category_id"] == 1
                      and type(item["image_id"]) is int and item["image_id"] == iid,
                      "Invalid category, image ID or mask result fields")
                s = item["score"]
                check(type(s) in (float, int) and math.isfinite(s) and 0 <= s <= 1,
                      "Invalid detection score")
                validate_rle(item["segmentation"])
                rows.append(item)
    check(state.hexdigest() == expected and seen == ids, "Prediction SHA256 or image coverage mismatch")
    check(rows, "No detections to export for stock loadRes")
    return rows, empty


def evaluate(db, ids, export):
    # Exercise the stock reader on the actual deliverable, with original annotation IDs and area.
    predictions = db.loadRes(str(export))
    ev = COCOeval(db, predictions, "segm")
    ev.params.imgIds = sorted(ids)
    ev.params.catIds = [1]
    ev.params.maxDets = [1, 10, 100]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    p = ev.eval["precision"][:, :, 0, 0, -1]
    check(p.shape == (10, 101) and np.isfinite(p).all() and p.min() >= 0,
          "Incomplete precision surface")
    values = dict(AP=float(p.mean() * 100))
    for index, threshold in enumerate(ev.params.iouThrs):
        values["AP%d" % round(threshold * 100)] = float(p[index].mean() * 100)
    for i, key in enumerate(("AP", "AP50", "AP75")):
        check(abs(100 * ev.stats[i] - values[key]) < 1.e-9, "Metric cross-check failed")
    return {k: values[k] for k in ("AP", "AP50", "AP75", "AP90", "AP95")}


def run(a):
    check(re.fullmatch(r"[A-Za-z0-9_.-]+", a.name) and a.name not in (".", ".."),
          "Use a prediction stem with no path")
    check(a.out.resolve() != a.export.resolve() and not a.out.exists() and not a.export.exists(),
          "Supply distinct new --out and --export paths")
    gt_sha, names_sha, n_images, n_gt = SPECS[a.split]
    receipt = a.directory / "receipt.json"
    arm = a.directory / (a.name + ".jsonl")
    receipt_bytes = receipt.read_bytes()
    info = json.loads(receipt_bytes, object_pairs_hook=unique)
    receipt_sha = sha256(receipt_bytes).hexdigest()
    meta = info["meta"]
    check((meta["split"], meta["roster"], meta["images"]) == (a.split, names_sha, n_images),
          "Receipt roster mismatch")
    expected = info["results"][a.name]["sha256"]
    check(digest(arm) == expected, "Prediction differs from receipt")
    with redirect_stdout(StringIO()):
        db, ids = roster(a.gt, a.split)
    rows, empty = read_arm(arm, expected, ids)
    a.export.parent.mkdir(parents=True, exist_ok=True)
    with a.export.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    coco_sha = digest(a.export)
    check(json.loads(a.export.read_bytes(), object_pairs_hook=unique) == rows,
          "COCO export changed detection values or order")
    count = len(rows)
    del rows
    with redirect_stdout(StringIO()):
        metrics = evaluate(db, ids, a.export)
    check(digest(a.gt) == gt_sha and digest(arm) == expected and digest(receipt) == receipt_sha
          and digest(a.export) == coco_sha, "Evidence changed during evaluation")
    summary = dict(split=a.split, name=a.name, images=n_images, annotations=n_gt,
                   detections=count, empty_images=empty, metric="COCO segm", units="percent",
                   max_dets=[1, 10, 100], metrics=metrics, sha256=expected, coco_sha256=coco_sha,
                   coco_bytes=a.export.stat().st_size, receipt_sha256=receipt_sha, gt_sha256=gt_sha,
                   sorted_names_sha256=names_sha, scoring_sha256=digest(Path(__file__)),
                   exact_detections_and_order=True, python=platform.python_version(),
                   numpy=np.__version__, pycocotools=version("pycocotools"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
    print(a.name, n_images, count, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("gt", "directory", "out", "export"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    run(parser.parse_args())
