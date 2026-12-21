"""Post-hoc DEV705 inshore/offshore evaluation from the official HRSID PNG rosters."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from . import metrics as m
else:
    import metrics as m


ROSTERS = {
    "inshore": (141140, "b15679743de1ac6501f2b0507602ea7fabdc76968ef46dd863ad25cf87ac63be", 1031, 132),
    "offshore": (630369, "edda01319facdeb2d3444dd08836e2c159b2007dff338fc11c3548c2b65c0ce6", 4573, 573),
}
ARMS = ("base", "local", "image", "uniform", "last", "local3")
SEEDS = ("5202", "5203")


def rosters(archive, gt):
    dev = {r["file_name"]: r["id"] for r in gt["images"]}
    seen, selection, sources = set(), {}, {}
    with ZipFile(archive) as z:
        for side, (length, digest, total, n) in ROSTERS.items():
            member = f"inshore_offshore/{side}.json"
            with z.open(member) as f:
                # Stop at the closing bracket of images. No instance rows are needed here.
                prefix = f.read(length)
            m.require(sha256(prefix).hexdigest() == digest and prefix.endswith(b"]") and
                      b'"annotations"' not in prefix, "Unexpected official shore roster")
            names = [r["file_name"] for r in json.loads(prefix + b"}")["images"]]
            m.require(len(set(names)) == len(names) == total and not seen.intersection(names),
                      "Nonunique image names or overlapping rosters")
            seen.update(names)
            selection[side] = {dev[name] for name in names if name in dev}
            m.require(len(selection[side]) == n, "Unexpected DEV membership")
            sources[side] = dict(member=member, images_prefix_bytes=length, images_prefix_sha256=digest,
                                 roster_size=total, dev_images=n)
    m.require(len(seen) == 5604 and len(dev) == 705 and set(dev) <= seen, "Incomplete membership")
    return selection, sources


def evaluate(root, work, subsets, seed, arm, locked):
    m.cv2.setNumThreads(1)
    gt, groups = m.ground_truth(root, "dev")
    images = {r["id"]: [r["height"], r["width"]] for r in gt["images"]}
    stream, digest = m.predictions(work/seed/"dev"/arm, images)
    global_arm = json.loads((work/seed/"dev.json").read_bytes())["arms"][arm]
    m.require(digest == global_arm["predictions_sha256"], "Stream differs from main experiment")
    scores = {k: v["score"] for k, v in stream.items()}
    if locked is not None:
        m.require(scores == locked["scores"], "Candidate identity mismatch")
    summary, locks = {}, {}
    for side, ids in subsets.items():
        sub = dict(gt, images=[r for r in gt["images"] if r["id"] in ids],
                   annotations=[a for a in gt["annotations"] if a["image_id"] in ids])
        predictions = {k: v for k, v in stream.items() if k[0] in ids}
        coco, matches = m.coco_score(sub, predictions)
        fixed = matches if locked is None else locked[side]
        rasters, shapes = m.load_polygons(sub)
        tags = {a["id"]: ["all"] for a in sub["annotations"]}
        detail, _, _ = m.diagnostic(predictions, matches, fixed, shapes, rasters, tags, groups, set())
        summary[side] = dict(images=len(ids), candidates=len(predictions), coco=coco, **detail["all"],
                             group_equal_iou=detail["all_valid"]["group_equal_iou"],
                             groups=detail["all_valid"]["groups"])
        locks[side] = fixed
    full = global_arm["by_stratum"]["all"]
    for k in ("gt", "missed_50", "fp_pixels", "fn_pixels", "gt_pixels", "fixed_pairs", "continuous_pairs"):
        m.require(sum(r[k] for r in summary.values()) == full[k], "DEV total mismatch: " + k)
    avg = sum(r["continuous_pairs"] * r["continuous_iou"] for r in summary.values()) / full["continuous_pairs"]
    m.require(abs(avg - full["continuous_iou"]) < 1e-9, "Fixed IoU mismatch")
    return summary, dict(locks, scores=scores) if locked is None else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "work", "archive", "out"):
        p.add_argument("--"+arg, required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    gt, _ = m.ground_truth(args.root, "dev")
    selected, sources = rosters(args.archive, gt)
    results = {seed: {} for seed in SEEDS}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        def submit(seed, arm, lock):
            return pool.submit(evaluate, args.root, args.work, selected, seed, arm, lock)
        bases = {s: submit(s, "base", None) for s in SEEDS}
        futures = {}
        for s in SEEDS:
            results[s]["base"], lock = bases[s].result()
            for arm in ARMS[1:]:
                futures[s, arm] = submit(s, arm, lock)
        for (s, arm), f in futures.items():
            results[s][arm], _ = f.result()
    report = dict(source="https://github.com/chaozhong2010/HRSID#dataset-download-link",
                  archive="https://drive.google.com/file/d/1xgXi8KC3MDWuu7Yp4n2J-LOPYLRszHAc/view",
                  rosters=sources, gt_sha256=m.DEV_SHA, dev_sha256={
                      s: sha256((args.work/s/"dev.json").read_bytes()).hexdigest() for s in SEEDS},
                  notes=["Post-hoc scene strata. Exact PNG filenames from images arrays only.",
                         "COCO AP and IoU in points. Each subset scored separately with all its original DEV labels.",
                         "missed_50 counts GT unmatched at raster IoU 0.5 per arm.",
                         "Pixel FP/FN and continuous IoU lock the corresponding base 0.5 COCO matches.",
                         "Continuous IoU uses valid polygons only. Means by pair and by equal source prefix.",
                         "Counts and pooled per-pair IoU independently reconciled to the complete DEV705 run."],
                  results=results)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for seed, arms in results.items():
        for arm, rows in arms.items():
            print(seed, arm, [(k, v["coco"]["AP"], v["continuous_iou"], v["fp_pixels"],
                               v["fn_pixels"], v["missed_50"]) for k, v in rows.items()])


if __name__ == "__main__":
    main()
