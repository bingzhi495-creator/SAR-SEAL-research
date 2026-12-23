"""Sensitivity of closed HRSID JPG results to exact train/test image duplication.

Remove only test images that match a 3,090-image project train member. Retain
the original member IDs, annotation IDs (including zero), area and matching
order, and all other test images. This is not an independent test split.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from importlib.metadata import version
from io import StringIO
from pathlib import Path
import argparse
import json
import sys

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import overlap
import evaluate as ev


def metrics(gt, dt, ids):
    with redirect_stdout(StringIO()):
        evaluator = COCOeval(gt, dt, "segm")
        evaluator.params.imgIds = sorted(ids)
        evaluator.params.catIds = [1]
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    result = dict(zip(("AP", "AP50", "AP75", "APs", "APm", "APl"), evaluator.stats[:6]))
    result["AR100"] = evaluator.stats[8]
    for t in (90, 95):
        p = evaluator.eval["precision"][np.isclose(evaluator.params.iouThrs, t/100), :, 0, 0, -1]
        result["AP" + str(t)] = p[p >= 0].mean()
    assert all(0 <= x <= 1 for x in result.values())
    return {k: float(v) * 100 for k, v in result.items()}


def score(job):
    key, labels, path, pin, expected, keep = job
    assert ev.digest(path) == pin
    db, groups = ev.ground_truth(labels, "test")
    raw = overlap.read(path)
    for row in raw:
        assert row["image_id"] in groups and row["category_id"] == 1
        assert 0. <= row["score"] <= 1. and row["segmentation"]["size"] == [800, 800]
        ev.check_rle(row["segmentation"]["counts"])
    with redirect_stdout(StringIO()):
        gt = COCO()
        gt.dataset = db
        gt.createIndex()
        dt = gt.loadRes(raw)
    full = metrics(gt, dt, groups)
    assert set(full) == set(expected)
    max_diff = max(abs(full[k] - expected[k]) for k in full)
    assert max_diff < 1e-8, (key, full, expected)
    subset = metrics(gt, dt, keep)
    assert ev.digest(path) == pin and ev.digest(labels) == ev.JPG_TEST
    print(key, round(full["AP"], 6), round(subset["AP"], 6), flush=True)
    return key, dict(prediction=pin, full=full, max_full_replay_error=max_diff, retained=subset,
                     difference={k: subset[k] - full[k] for k in full})


def main(a):
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled")
    overlap.cv2.setNumThreads(1)
    history = overlap.read(HERE / "results/overlap.json")
    assert ev.digest(Path(overlap.__file__)) == history["source"]
    rosters, fingerprints = overlap.hrsid(a.hrsid, a.work)
    assert fingerprints == history["inputs"]["HRSID"]
    dropped = {}
    for mode in ("gray", "rgb", "jpeg"):
        train = {d[mode] for d in rosters["train"].values()}
        dropped[mode] = {k for k, d in rosters["test"].items() if d[mode] in train}
    assert len(dropped["gray"]) == 2 and dropped["gray"] == dropped["rgb"] == dropped["jpeg"]
    names = set(rosters["test"]) - dropped["gray"]
    assert len(names) == 1960
    labels = a.hrsid / "annotations/test2017.json"
    db, all_ids = ev.ground_truth(labels, "test")
    keep = {r["id"] for r in db["images"] if r["file_name"] in names}
    assert len(keep) == len(names)
    retained = [t for t in db["annotations"] if t["image_id"] in keep]
    native = HERE.parent / "sar_efficiency_20261223/results"
    prior_metrics = overlap.read(native / "test.json")["results"]
    prior_files = overlap.read(native / "errors.json")["systems"]
    jobs = [(key, labels, a.coco / (key + ".json"), prior_files[key]["prediction"],
             prior_metrics[key]["metrics"], keep) for key in ("pair_size", "old", "mono_size")]
    cat = overlap.read(HERE.parent / "sar_compare_20261223/results/cat_index.json")["cat"]
    gcba = overlap.read(HERE.parent / "sar_rebuild_20261223/results/gcba.json")["systems"]["gcba"]
    jobs += [("cat", labels, a.cat, cat["coco_sha256"], cat["metrics"], keep),
             ("gcba", labels, a.gcba, gcba["pred_sha256"], gcba["metrics"], keep)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = dict(pool.map(score, jobs))
    report = dict(source=ev.digest(Path(__file__)), overlap=ev.digest(HERE / "results/overlap.json"),
                  ground_truth=ev.JPG_TEST, pycocotools=version("pycocotools"),
                  metric="COCO segm 0.50:0.95, original IDs and areas, maxDets 100, percent",
                  removed="Two whole-image exact duplicates against project HRSID JPG train only.",
                  protocol="Fixed predictions. No per-model image exclusion, refitting, or threshold selection.",
                  full_images=len(all_ids), full_instances=len(db["annotations"]),
                  retained_images=len(keep), retained_instances=len(retained),
                  unique_retained_gray=len({rosters["test"][k]["gray"] for k in names}),
                  retained_groups=len({all_ids[k] for k in keep}),
                  retained_roster=overlap.sha("\n".join(sorted(names)).encode("utf8")), systems=results)
    with a.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print("verified", len(keep), len(retained))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("hrsid", "work", "coco", "cat", "gcba", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    main(p.parse_args())
