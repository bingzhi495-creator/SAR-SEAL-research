"""Persist stable score-sorted predictions and verify them with an independent COCO run.

Run emit once in the scikit-learn environment, then verify in the detector's
pycocotools environment. Supply the same --runs, --queries, --selection,
--reference and --out arguments. Each run receives its own new subdirectory.
The original native_ranks and query IDs travel with each prediction.
"""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

STOCK = "STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl"
OUTPUT = "RERANKED_PREDICTIONS_PRIVATE.jsonl"
GT = "HRSID_OFFICIAL_PNG_DEV705_AUDIT_ACTUAL_PRIVATE_20261109_01/DEV_ORIGINAL_GT_PRIVATE.json"
GT_SHA = "393b3da233991dc5fafc98b4ddeaa341b042d9571434ef8ce53c3f2fdada5628"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read(path):
    data = path.read_bytes()
    return [json.loads(line) for line in data.splitlines()], sha256(data).hexdigest()


def lookup(blocks):
    by_id = {r["image_id"]: r for r in blocks}
    require(len(blocks) == len(by_id) == 705, "Incomplete or duplicate DEV image")
    return by_id


def box_map(row, q):
    n = len(row["coco"])
    require(row["image_id"] == q["image_id"] and row["native_ranks"] == q["native_ranks"]
            and len(set(row["native_ranks"])) == n == len(set(q["native_ids"])) == len(q["native_ids"]),
            "Different native identities")
    paired = []
    for j, det in zip(q["native_ids"], row["coco"]):
        b = q["raw_boxes_cxcywh"][j]
        require(len(b) == 4 and np.isfinite(b).all() and q["ship_scores"][j] == det["score"],
                "Unaligned box or detector score")
        paired.append((j, b))
    return paired


def rerank(row, q, scores):
    boxes = box_map(row, q)
    iid, ranks = row["image_id"], row["native_ranks"]
    order = sorted(range(len(ranks)), key=lambda j: -scores[iid, ranks[j]])
    return dict(image_id=iid, native_ranks=[ranks[j] for j in order],
                native_ids=[boxes[j][0] for j in order],
                boxes_cxcywh=[boxes[j][1] for j in order],
                coco=[dict(row["coco"][j], score=scores[iid, ranks[j]]) for j in order])


def emit(args, runs, queries, refs, choice):
    import rank
    require(args.fit is not None, "--fit required for emit")
    models, training = rank.fit(args.root, args.fit, select=False)
    for k in ("model", "features", "seed", "sklearn", "fit_predictions_sha256",
              "images", "learned_support", "floor"):
        require(training[k] == choice[k], "Unexpected training parameter " + k)
    branch = choice["selected"]
    alpha = choice["arms"][branch]["alpha"]
    dim = rank.ARMS[branch][0]
    for tag, source in runs.items():
        original, digest = read(source/STOCK)
        require(digest == refs[tag]["predictions_sha256"], "Unexpected upstream predictions")
        query, qdigest = read(queries[tag]/"QUERIES_PRIVATE.jsonl")
        by_id = lookup(query)
        require(by_id.keys() == lookup(original).keys(), "Query membership")
        rows, checked = rank.m.predictions(source, {i: [800, 800] for i in by_id})
        require(checked == digest, "Input changed while reading")
        keys, x, _ = rank.extract(rows)
        estimates = models[branch].predict(x[:, :dim])
        after = rank.rescored(rows, keys, estimates, alpha)
        scores = {k: v["score"] for k, v in after.items()}
        folder = args.out/tag
        folder.mkdir(parents=True, exist_ok=False)
        with (folder/OUTPUT).open("xb") as f:
            for row in original:
                record = rerank(row, by_id[row["image_id"]], scores)
                f.write((encode(record)+"\n").encode("utf-8"))
        ticket = dict(stock_sha256=digest, queries_sha256=qdigest,
                      selection_sha256=sha256(args.selection.read_bytes()).hexdigest(),
                      sorted_sha256=sha256((folder/OUTPUT).read_bytes()).hexdigest(),
                      branch=branch, alpha=alpha, floor=choice["floor"], rescored=len(keys))
        (folder/"receipt.json").write_text(encode(ticket)+"\n", encoding="utf-8")
        print(tag, "exported", len(scores), "candidates", flush=True)


def check_identity(before, after, query, floor):
    items, moved, changed, eligible = 0, 0, 0, 0
    orig, sorted_rows, by_id = map(lookup, (before, after, query))
    require(orig.keys() == sorted_rows.keys() == by_id.keys(), "Different image sets")
    lengths = []
    for iid, row in orig.items():
        fresh = sorted_rows[iid]
        pairs = box_map(row, by_id[iid])
        ranks = row["native_ranks"]
        lengths.append(len(ranks))
        require(len(fresh["native_ranks"]) == len(fresh["coco"]) == len(fresh["native_ids"])
                == len(fresh["boxes_cxcywh"]) == len(ranks)
                and sorted(fresh["native_ranks"]) == ranks, "Different rank set")
        order = {r: j for j, r in enumerate(ranks)}
        previous = (-1., -1)
        for j, rank in enumerate(fresh["native_ranks"]):
            old = order[rank]
            source, det = row["coco"][old], fresh["coco"][j]
            s = det["score"]
            require(0 <= s <= 1 and (-s, old) >= previous, "Order or tie violation")
            previous = (-s, old)
            require(source["image_id"] == iid and source["category_id"] == 1 and
                    dict(det, score=source["score"]) == source, "Non-score mutation")
            require((fresh["native_ids"][j], fresh["boxes_cxcywh"][j]) == pairs[old],
                    "Changed box or query identity")
            require(source["score"] >= floor or s == source["score"], "Score-floor violation")
            items += 1
            moved += j != old
            changed += s != source["score"]
            eligible += source["score"] >= floor
    return dict(candidates=items, eligible=eligible, changed_scores=changed, moved_within_image=moved,
                min_per_image=min(lengths), max_per_image=max(lengths),
                exact_mask_and_box_identity=True, stable_order=True)


def independent_score(truth, blocks):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    require(sha256(truth.read_bytes()).hexdigest() == GT_SHA, "Unexpected DEV GT")
    with redirect_stdout(StringIO()):
        gt = COCO(str(truth))
        require(gt.imgs.keys() == lookup(blocks).keys() and len(gt.anns) == 1782, "GT roster")
        dets = [dict(image_id=b["image_id"], category_id=d["category_id"], score=d["score"],
                     segmentation=d["segmentation"]) for b in blocks for d in b["coco"]]
        ev = COCOeval(gt, gt.loadRes(dets), "segm")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    require(ev.params.maxDets == [1, 10, 100] and abs(ev.params.iouThrs[8]-.9) < 1e-12,
            "Unexpected COCO defaults")
    result = dict(zip(("AP", "AP50", "AP75", "APs", "APm", "APl"), 100*ev.stats[:6]))
    prec = ev.eval["precision"][8, :, 0, 0, -1]
    result.update(AP90=100*float(prec[prec >= 0].mean()), AR100=100*ev.stats[8])
    return result


def verify(args, runs, queries, refs, choice):
    report = dict(images=705, annotations=1782, gt_sha256=GT_SHA, split="DEV705",
                  pycocotools=version("pycocotools"), results={})
    for tag, source in runs.items():
        folder = args.out/tag
        ticket = json.loads((folder/"receipt.json").read_bytes())
        before, src_hash = read(source/STOCK)
        after, out_hash = read(folder/OUTPUT)
        query, qhash = read(queries[tag]/"QUERIES_PRIVATE.jsonl")
        require(ticket["stock_sha256"] == src_hash == refs[tag]["predictions_sha256"]
                and ticket["queries_sha256"] == qhash and ticket["sorted_sha256"] == out_hash
                and ticket["selection_sha256"] == sha256(args.selection.read_bytes()).hexdigest()
                and ticket["branch"] == choice["selected"], "Export identity check failed")
        identity = check_identity(before, after, query, choice["floor"])
        require(identity["eligible"] == ticket["rescored"] == refs[tag]["rescored"]
                and identity["candidates"] == refs[tag]["candidates"], "Count mismatch")
        scored = {}
        for name, data in (("native", before), (choice["selected"], after)):
            values = independent_score(args.root/GT, data)
            expected = refs[tag]["coco"][name]
            diff = max(abs(values[k]-expected[k]) for k in values)
            require(diff <= 1e-9, "Independent COCO results diverge")
            scored[name] = dict(values, max_abs_difference=diff)
        report["results"][tag] = dict(**ticket, **identity, coco=scored)
        print(tag, scored[choice["selected"]], flush=True)
    (args.out/"verification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                              encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("emit", "verify"))
    for k in ("root", "reference", "selection", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--fit", type=Path)
    for k in ("runs", "queries"):
        p.add_argument("--"+k, nargs="+", required=True)
    args = p.parse_args()
    runs, queries = ({k: Path(v) for k, v in (s.split("=", 1) for s in specs)}
                     for specs in (args.runs, args.queries))
    require(len(runs) == len(args.runs) == len(args.queries) and runs.keys() == queries.keys()
            and all(k not in ("", ".", "..") and Path(k).name == k for k in runs), "Invalid tags")
    reference = json.loads(args.reference.read_bytes())
    choice = json.loads(args.selection.read_bytes())
    require(reference["selection_sha256"] == sha256(args.selection.read_bytes()).hexdigest()
            and reference["gt_sha256"] == GT_SHA, "Wrong evaluation reference")
    (emit if args.mode == "emit" else verify)(args, runs, queries, reference["results"], choice)


if __name__ == "__main__":
    main()
