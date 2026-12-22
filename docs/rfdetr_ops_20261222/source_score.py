"""Evaluate independent score and mask replacements on all DEV705 candidates.

--base is a COCO JSON array. Each --changes JSONL record has a unique name
and edits [[zero_based_array_index, score_or_null, compressed_RLE_or_null], ...].
Null retains that field from the original candidate. The reference is always scored.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import isfinite
from pathlib import Path
from time import perf_counter


def initialize(root, base, changes):
    global gt, reference, source, m
    from rank import m

    gt, _ = m.ground_truth(root, "dev")
    sizes = {i["id"]: [i["height"], i["width"]] for i in gt["images"]}
    original = json.loads(base.read_bytes())
    m.require(isinstance(original, list) and original, "Expected a COCO detection array")
    reference = {}
    for index, d in enumerate(original):
        m.require(d["category_id"] == 1 and d["image_id"] in sizes
                  and d["segmentation"]["size"] == sizes[d["image_id"]]
                  and isinstance(d["segmentation"]["counts"], str)
                  and isfinite(d["score"]), f"Invalid detection {index}")
        # COCO.loadRes uses box area if 'bbox' is present. Match m.predictions
        # and let it derive the area and box from each current mask instead.
        reference[index] = {k: d[k] for k in ("image_id", "category_id", "score", "segmentation")}
    source = changes


def score(offset):
    start = perf_counter()
    rows = reference.copy()
    name = None
    if offset is not None:
        with source.open("rb") as stream:
            stream.seek(offset)
            record = json.loads(stream.readline())
        name = record["name"]
        m.require(isinstance(name, str) and name and isinstance(record["edits"], list),
                  f"Invalid change record at byte {offset}")
        edited = set()
        for index, value, rle in record["edits"]:
            m.require(type(index) is int and index in reference and index not in edited,
                      f"{name} invalid or duplicate index {index}")
            edited.add(index)
            d = reference[index].copy()
            if value is not None:
                m.require(type(value) in (int, float) and isfinite(value),
                          f"{name} invalid score at {index}")
                d["score"] = value
            if rle is not None:
                m.require(rle["size"] == d["segmentation"]["size"] and isinstance(rle["counts"], str),
                          f"{name} invalid RLE at {index}")
                d["segmentation"] = rle
            # Replacing existing keys preserves input order for COCO's stable ties.
            rows[index] = d
    # coco_score copies the GT and detection dicts before calling pycocotools.
    metrics, _ = m.coco_score(gt, rows)
    return name, metrics, perf_counter() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "changes", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")

    start = perf_counter()
    # Send only byte offsets to spawned workers, including a sentinel for base.
    tasks = [None]
    with args.changes.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if line.strip():
                tasks.append(offset)
    results = {}
    workers = min(args.workers, len(tasks))
    with ProcessPoolExecutor(workers, initializer=initialize,
                             initargs=(args.root, args.base, args.changes)) as pool:
        for name, metrics, elapsed in pool.map(score, tasks):
            if name is None:
                base = metrics
            elif name in results:
                raise ValueError(f"Duplicate change name {name}")
            else:
                results[name] = metrics
            print(name or "[base]", f"AP={metrics['AP']:.9f}", f"{elapsed:.2f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(base=base, results=results), indent=2, allow_nan=False)
                        + "\n", encoding="utf-8")
    print(f"{len(tasks)} evaluations, {workers} workers, {perf_counter()-start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
