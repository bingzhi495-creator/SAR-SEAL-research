"""Small-sample diagnostic on the intersection of DEV705 and RSI4EO VAL552.

Example: python -I -B -X utf8 overlap.py --gt train2017.json --rf old.jsonl
    --directory completed_val --names ref one --out overlap.json

The RF arm is the pre-existing PNG sd_focus fusion. Each comparison arm must
cover the complete JPG validation roster. Shared image IDs identify the same
chip coordinates, but the encodings and training/inference budgets differ.
The pooled AP is scored directly on 29 images and is not a per-prefix average.
"""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from evaluate import digest, require


RF_SHA = "dda643bd3d0a8bf5aa0aa7510cb83263283e92d97eda9e0f987617e3f5d62ae4"
RF = "rf_sd_focus"
EXPECTED = {"P0104": (16, 49), "P0134": (13, 76), "combined": (29, 125)}


def partitions(path):
    dev, dev_groups = ev.ground_truth(path, "dev")
    val, val_groups = ev.ground_truth(path, "val")
    shared = dev_groups.keys() & val_groups.keys()
    original = {r["id"]: r for r in dev["images"]}
    rows = [r for r in val["images"] if r["id"] in shared]
    require(all(original[r["id"]] == r for r in rows), "Inconsistent shared images")
    prefix = {r["id"]: r["file_name"].split("_")[0] for r in rows}
    require(set(prefix.values()) == {"P0104", "P0134"}, "Unexpected common sources")
    require([r for r in dev["annotations"] if r["image_id"] in shared] ==
            [r for r in val["annotations"] if r["image_id"] in shared],
            "Inconsistent annotations")
    subsets = {}
    for group, counts in EXPECTED.items():
        images = [r for r in rows if group == "combined" or prefix[r["id"]] == group]
        ids = {r["id"] for r in images}
        ann = [r for r in val["annotations"] if r["image_id"] in ids]
        require((len(ids), len(ann)) == counts, "Unexpected population for " + group)
        subsets[group] = dict(val, images=images, annotations=ann)
    return subsets, dev_groups, val_groups


def summarize(gt, predictions):
    ids = {i["id"] for i in gt["images"]}
    rows = [dict(d) for d in predictions if d["image_id"] in ids]
    with redirect_stdout(StringIO()):
        db = ev.COCO()
        db.dataset = deepcopy(gt)
        db.createIndex()
        if rows:
            det = db.loadRes(rows)
        else:
            det = ev.COCO()
            det.dataset = dict(gt, annotations=[])
            det.createIndex()
        metric = ev.COCOeval(db, det, "segm")
        metric.params.catIds = [1]
        metric.params.imgIds = sorted(ids)
        metric.params.maxDets = [1, 10, 100]
        metric.evaluate()
        metric.accumulate()
        metric.summarize()
    precision = metric.eval["precision"][:, :, 0, 0, -1]
    require(precision.shape == (10, 101) and ev.np.all(ev.np.isfinite(precision))
            and precision.min() >= 0, "Incomplete COCO precision")
    scores = dict(zip(("AP", "AP50", "AP75"), metric.stats[:3]))
    scores["AP90"] = precision[ev.np.isclose(metric.params.iouThrs, .90)].mean()
    require(abs(precision.mean() - scores["AP"]) < 1.e-9, "COCO AP cross-check failed")
    return dict(detections=len(rows), metrics={k: 100 * float(v) for k, v in scores.items()})


def run(args):
    require(not args.out.exists(), "Choose a new output JSON")
    require(digest(args.rf) == RF_SHA, "Expected the frozen DEV705 RF fusion")
    subsets, dev_groups, val_groups = partitions(args.gt)
    inputs = [(RF, args.rf, dev_groups, RF_SHA)]
    require(bool(args.names) == bool(args.directory), "Provide both --directory and --names")
    require(args.names or not args.validation, "--validation needs completed VAL inputs")
    if args.names:
        require(len(set(args.names)) == len(args.names) and RF not in args.names,
                "Duplicate or reserved prediction name")
        files = {p.stem: p for p in args.directory.glob("*.jsonl") if p.is_file()}
        require(all(name in files for name in args.names), "Missing VAL prediction file")
        val = None
        if args.validation:
            val = json.loads(args.validation.read_bytes(), object_pairs_hook=ev.unique)
            require(val["split"] == "val" and val["gt_sha256"] == ev.JPG_TRAIN and
                    val["sorted_names_sha256"] == ev.SPLITS["val"][3], "Wrong VAL summary")
        for name in args.names:
            sha = digest(files[name])
            if val:
                require(val["results"][name]["sha256"] == sha, "VAL prediction digest mismatch")
            inputs.append((name, files[name], val_groups, sha))
    result = dict(
        scope="Small-sample diagnostic only. Two shared prefixes do not establish generalization.",
        caveat="RF uses PNG chips, FIT2937 and eight detector passes. VAL uses JPG chips. "
               "Training data and inference budgets are not matched. No architecture or SOTA claim.",
        metric="COCO segm", units="percent", max_dets=[1, 10, 100],
        gt_sha256=ev.JPG_TRAIN, scoring_sha256=digest(Path(__file__)),
        evaluator_sha256=digest(Path(ev.__file__)), pycocotools=ev.version("pycocotools"),
        reference=RF, inputs={}, groups={})
    for key, gt in subsets.items():
        names = sorted(r["file_name"] for r in gt["images"])
        result["groups"][key] = dict(images=len(names), annotations=len(gt["annotations"]),
                                     sorted_names_sha256=sha256("\n".join(names).encode()).hexdigest(),
                                     results={})
    for name, path, roster, sha in inputs:
        rows, empty, unsorted = ev.read_detections(path, roster, sha)
        result["inputs"][name] = dict(sha256=sha, images=len(roster), detections=len(rows),
                                      empty_images=empty, unsorted_images=unsorted,
                                      source="DEV705 PNG" if name == RF else "VAL552 JPG")
        for key, gt in subsets.items():
            table = result["groups"][key]["results"]
            rec = summarize(gt, rows)
            table[name] = rec
            rec["delta_vs_rf"] = {k: val - table[RF]["metrics"][k] for k, val in rec["metrics"].items()}
            print(name, key, rec["metrics"], flush=True)
        del rows
    require(digest(args.gt) == ev.JPG_TRAIN and all(digest(p) == sha for _, p, _, sha in inputs),
            "Inputs changed during analysis")
    payload = json.dumps(result, indent=2, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        stream.write(payload + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gt", "rf", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--validation", type=Path, help="Optional existing evaluate.py VAL summary")
    run(parser.parse_args())
