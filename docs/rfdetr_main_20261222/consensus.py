"""CPU-only RLE voting and score consistency on fixed source-selected detections.

Reads completed prediction exports. No annotation or detector inputs are used.
Run score.py separately on the output directory.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from pycocotools import mask

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transfer as tr


SEEDS = (5202, 5203)
ARMS = ("lie", "gray", "ps", "shuffle")
PLANS = (("vote50", .50, 0.), ("vote75", .75, 0.),
         ("pen10", None, .10), ("pen30", None, .30), ("pen60", None, .60),
         ("vote50_pen30", .50, .30))


def read_index(extra, work, seed, roster):
    """Check the 164 original scores and every native query against the anchor."""
    folder = work / str(seed) / "fine/dev"
    raw = (folder / "export.json").read_bytes()
    info = json.loads(raw)
    table, receipt = tr.query_table(extra, work, seed, roster)
    quality = (folder / "quality_PRIVATE.json").read_bytes()
    tr.require(info["quality_sha256"] == sha256(quality).hexdigest() == receipt["quality_sha256"]
               and info["seed"] == seed and info["split"] == "dev" and info["images"] == len(roster),
               f"Inconsistent export for {seed}")
    index = {iid: [] for iid in roster}
    for iid, s, rank, q in table:
        tr.require(s == seed, "Wrong anchor")
        index[iid].append((rank, q))
    for row in json.loads(quality):
        slots = sorted(index[row["image_id"]])
        tr.require([q for _, q in slots] == row["ship_queries"], "Native query order changed")
        index[row["image_id"]] = [(r, q, row["original"][q]) for r, q in slots]
    receipt.update(export_sha256=sha256(raw).hexdigest(),
                   arms={arm: info["arms"][arm] for arm in ("base", *ARMS)})
    return index, receipt


def read_masks(work, seed, arm, index, receipt):
    """Detail JSONL has ranks but no query IDs. Resolve them via checked originals."""
    expected = receipt["arms"][arm]
    data = (work / str(seed) / "fine/dev" / arm / tr.STOCK).read_bytes()
    tr.require(sha256(data).hexdigest() == expected["sha256"], f"Changed export {seed} {arm}")
    result, seen = {}, set()
    for row in map(json.loads, data.splitlines()):
        iid = row["image_id"]
        tr.require(iid in index and iid not in seen, f"Image mismatch {seed} {arm}")
        seen.add(iid)
        slots = index[iid]
        tr.require(row["native_ranks"] == [rank for rank, _, _ in slots] and
                   len(row["coco"]) == len(slots), f"Rank mismatch {seed} {arm} {iid}")
        for (rank, q, original), d in zip(slots, row["coco"], strict=True):
            rle = d["segmentation"]
            tr.require(d["image_id"] == iid and d["category_id"] == 1 and d["score"] == original
                       and rle["size"] == [800, 800] and isinstance(rle["counts"], str),
                       f"Bad detail detection {seed} {arm} {iid} {rank} {q}")
            result[iid, seed, rank, q] = rle
    tr.require(seen == index.keys() and len(result) == expected["detections"] ==
               receipt["mapped_queries"], f"Incomplete stream {seed} {arm}")
    return result


def majority(a, b, c):
    # Pixels in any of the three pairwise intersections have two or more votes.
    if b == c:
        return b
    if a == b or a == c:
        return a
    pairs = [mask.merge([x, y], intersect=True) for x, y in ((a, b), (a, c), (b, c))]
    result = mask.merge(pairs, intersect=False)
    return dict(size=result["size"], counts=result["counts"].decode("ascii"))


def agreement(blocks, details):
    """Measure overlap before any voting. Singletons participate in penalties only."""
    shape = (len(blocks), len(tr.RANKS))
    mean = np.empty(shape, dtype=np.float64)
    lower = np.full(shape, -1., dtype=np.float64)
    changes = {}
    paired = empty = 0
    used = set()
    for i, row in enumerate(blocks):
        iid = row["image_id"]
        for j, (d, left, right) in enumerate(zip(row["coco"], row[tr.ORIGIN], row[tr.PARTNER],
                                                 strict=True)):
            a = d["segmentation"]
            keys = [(iid, *left)]
            if right is not None:
                tr.require(right[0] != left[0], "Pair must span both seeds")
                keys.append((iid, *right))
                paired += 1
            tr.require(all(k in details and k not in used for k in keys), "Reused or missing query")
            used.update(keys)
            masks = [details[k] for k in keys]
            # Compute just one or two IoUs per candidate without decoding dense planes.
            ious = mask.iou([a], masks, [0] * len(masks))[0]
            mean[i, j] = float(ious[0]) if right is None else .5 * (ious[0] + ious[1])
            if a["counts"] == EMPTY:
                empty += sum(m["counts"] == EMPTY for m in masks)
            if right is not None:
                lower[i, j] = min(ious)
                if lower[i, j] >= .50:
                    voted = majority(a, *masks)
                    if voted != a:
                        changes[i, j] = voted
    tr.require(np.all((0 <= mean) & (mean <= 1)), "Invalid detail-mask IoUs")
    return mean, lower, changes, dict(paired=paired, single=mean.size-paired, empty_pairs=empty,
                                     mean_iou=tr.summary(mean))


# Canonical COCO representation of a single background run. COCO assigns zero
# IoU to two empty masks. Record their frequency in the export summary.
EMPTY = mask.frPyObjects([dict(size=[800, 800], counts=[640000])], 800, 800)[0]["counts"].decode("ascii")


def export(out, label, blocks, source, arm=None, threshold=None, weight=0., evidence=None):
    scores = source
    eligible = altered = 0
    changes = {}
    if evidence is not None:
        mean, lower, votes, _ = evidence
        if threshold is not None:
            eligible = int(np.count_nonzero(lower >= threshold))
            changes = {k: v for k, v in votes.items() if lower[k] >= threshold}
            altered = len(changes)
        if weight:
            scores = source * np.exp(-weight * (1-mean))
    prior = np.argsort(-source, kind="stable")
    rerank = np.argsort(-np.take_along_axis(scores, prior, 1), kind="stable")
    order = np.take_along_axis(prior, rerank, 1)
    sorted_scores = np.take_along_axis(scores, order, 1)
    tr.require(np.all(np.diff(sorted_scores, axis=1) <= 0), "Score order")
    folder = out / label
    folder.mkdir()
    digest = sha256()
    with (folder / tr.STOCK).open("xb") as stream:
        for i, row in enumerate(blocks):
            indices = order[i].tolist()
            dets = []
            for j in indices:
                d = row["coco"][j]
                dets.append(dict(d, score=float(scores[i, j]),
                                 segmentation=changes.get((i, j), d["segmentation"])))
            obj = dict(image_id=row["image_id"], native_ranks=tr.RANKS, coco=dets,
                       origin_seed_rank_query=[row[tr.ORIGIN][j] for j in indices],
                       paired_seed_rank_query=[row[tr.PARTNER][j] for j in indices])
            line = (json.dumps(obj, separators=(",", ":"), allow_nan=False)+"\n").encode()
            stream.write(line)
            digest.update(line)
    result = dict(sha256=digest.hexdigest(), detections=scores.size, detail=arm,
                  both_iou_min=threshold, penalty=weight, vote_eligible=eligible,
                  changed_masks=altered, changed_scores=int(np.count_nonzero(source != scores)),
                  moved_ranks=int(np.count_nonzero(order != prior)), scores=tr.summary(sorted_scores))
    print(label, eligible, altered, result["changed_scores"], result["moved_ranks"], flush=True)
    return result


def run(a):
    blocks, baselines, edits = tr.historical(a.extra, a.prior)
    source = baselines["source"]
    roster = {row["image_id"] for row in blocks}
    inputs, indices = {}, {}
    for seed in SEEDS:
        indices[seed], inputs[seed] = read_index(a.extra, a.work, seed, roster)
        read_masks(a.work, seed, "base", indices[seed], inputs[seed])
    report = dict(split="dev", images=len(roster), detections=source.size, inputs=inputs,
                  historical_sha256=tr.PINS, source_selection=tr.COMBO, source_score_edits=edits,
                  exact_source_replay=True, vote="Majority of source plus both detail masks",
                  score="source * exp(-weight * (1 - mean IoU before voting))",
                  empty_union_iou=0, details={}, arms={})
    a.out.mkdir(parents=True, exist_ok=False)
    report["arms"]["source_base"] = export(a.out, "source_base", blocks, source)
    for arm in ARMS:
        details = {}
        for seed in SEEDS:
            details.update(read_masks(a.work, seed, arm, indices[seed], inputs[seed]))
        evidence = agreement(blocks, details)
        report["details"][arm] = evidence[-1]
        for suffix, threshold, weight in PLANS:
            label = arm + "_" + suffix
            report["arms"][label] = export(a.out, label, blocks, source, arm, threshold,
                                           weight, evidence)
    (a.out / "export.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                       encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("extra", "prior", "work", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
