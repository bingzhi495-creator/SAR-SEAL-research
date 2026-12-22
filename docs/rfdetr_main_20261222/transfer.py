"""CPU-only query quality transfer onto two fixed 70,500-detection streams.

Consumes prediction exports only. Pass the resulting --out directory to score.py
separately. New quality scores never affect pair selection, masks, or membership.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

STOCK = "STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl"
COMBO = "combo_b0.025_n0.075"
HEADS = ("plain", "lie", "shuffle", "avg")
RANKS = list(range(1, 101))
ORIGIN, PARTNER = "origin_seed_rank_query", "paired_seed_rank_query"
PINS = {
    "agree75": "505e06083db63f4891c021d87a621e312fb7e7614915bf671a82419e683388ba",
    "edits": "6501315cd30626f8f733f86430f13a3e2bb82ff73cbf48132b9e16d11a4502c9",
    "source": "6f798388e58f04d3e28ea99292e55d27535c8e66c9e7ac0342f75d069e4162cf",
    "queries_5202": "bc2cc4b51c6e75664559d2284c3ba2796d9a9a1baa9b5d6072145b13c6439954",
    "queries_5203": "7b8071dae381c367ea2111701064876e5c86a932a71ef2a020eb32d8b44215da",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(path, key):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == PINS[key], f"Historical input mismatch: {key}")
    return data


def probability(values, shape):
    x = np.asarray(values, dtype=np.float64)
    require(x.shape == shape and np.all((0 <= x) & (x <= 1)), "Invalid probabilities")
    return x


def summary(values):
    return dict(min=float(values.min()), mean=float(values.mean()), max=float(values.max()),
                f64le_sha256=sha256(values.astype("<f8", copy=False).tobytes()).hexdigest())


def historical(extra, prior):
    raw = checked(extra / "union/share/agree75" / STOCK, "agree75")
    blocks = [json.loads(line) for line in raw.splitlines()]
    require(len(blocks) == len({r["image_id"] for r in blocks}) == 705, "Union roster")
    for row in blocks:
        require(row["native_ranks"] == RANKS and
                len(row[ORIGIN]) == len(row[PARTNER]) == len(row["coco"]) == 100, "Union roster")
        require(all(d["image_id"] == row["image_id"] and d["category_id"] == 1 and
                    d["segmentation"]["size"] == [800, 800] for d in row["coco"]), "Invalid mask")
    flat = [d for r in blocks for d in r["coco"]]
    agree = probability([d["score"] for d in flat], (70500,)).reshape(705, 100)
    require(np.all(np.diff(agree, axis=1) <= 0), "Incorrect union order")

    # Edit indices refer to the original flat union, before any new sort.
    root = prior / "source"
    changes = checked(root / "joint_share.jsonl", "edits")
    selected = [r for r in map(json.loads, changes.splitlines()) if r["name"] == COMBO]
    require(len(selected) == 1, "Missing or repeated historical selection")
    modified = set()
    for index, score, mask in selected[0]["edits"]:
        require(0 <= index < len(flat) and index not in modified and mask is None and
                0 <= score <= 1, "Expected one score-only edit per index")
        modified.add(index)
        flat[index] = dict(flat[index], score=score)
    source = np.asarray([d["score"] for d in flat]).reshape(705, 100)
    order = np.argsort(-source, kind="stable")
    expected = json.loads(checked(root / "DEV705_source_selected_PRIVATE.coco.json", "source"))
    require([flat[100*i+j] for i, ix in enumerate(order) for j in ix] == expected,
            "Rebuilt detections do not match the archived source selection")
    return blocks, {"agree75": agree, "source": source}, len(modified)


def query_table(extra, work, seed, roster):
    path = work / str(seed) / "fine/dev/quality_PRIVATE.json"
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    receipt = path.with_name("export.json")
    if receipt.exists():
        info = json.loads(receipt.read_bytes())
        require(info["quality_sha256"] == digest and info["seed"] == seed and
                info["split"] == "dev" and info["images"] == 705, f"Quality receipt {seed}")
    samples = json.loads(raw)
    new = {r["image_id"]: r for r in samples}
    require(len(samples) == len(new) == 705 and new.keys() == roster, f"Quality roster {seed}")
    query_path = extra / "mirror" / str(seed) / "d4equal/QUERIES_PRIVATE.jsonl"
    original = checked(query_path, f"queries_{seed}")
    table, seen = {}, set()
    for row in map(json.loads, original.splitlines()):
        iid = row["image_id"]
        require(iid in new and iid not in seen, "Anchor image mismatch")
        seen.add(iid)
        current = new[iid]
        ids, ranks = row["native_ids"], row["native_ranks"]
        require(current["ship_queries"] == ids and len(ids) == len(set(ids)) and
                ranks == [j+1 for j, label in enumerate(row["joint_labels"]) if label == 0],
                f"Query mismatch for seed {seed} image {iid}")
        old = probability(row["ship_scores"], (164,))
        fresh = probability(current["original"], (164,))
        if not np.array_equal(fresh, old):
            raise ValueError(f"Ship scores changed for {seed} image {iid}, "
                             f"max error {np.abs(fresh-old).max():.9g}")
        estimates = probability([current["scores"][h] for h in HEADS[:3]], (3, 164)).T
        for rank, q in zip(ranks, ids, strict=True):
            require(row["joint_query_ids"][rank-1] == q and row["joint_scores"][rank-1] == old[q],
                    f"Historical anchor does not match native rank {rank}")
            table[iid, seed, rank, q] = estimates[q]
    require(seen == roster, "Incomplete anchor table")
    return table, dict(quality_sha256=digest, images=len(seen), original_slots=164*len(seen),
                       mapped_queries=len(table), exact_ship_queries=True, exact_original=True)


def transfer(blocks, table):
    values = np.empty((705, 100, 4), dtype=np.float64)
    used = set()
    paired = 0
    for i, row in enumerate(blocks):
        for j, (origin, partner) in enumerate(zip(row[ORIGIN], row[PARTNER], strict=True)):
            a = (row["image_id"], *origin)
            require(a in table and a not in used, f"Invalid origin {a}")
            used.add(a)
            score = table[a]
            if partner is not None:
                b = (row["image_id"], *partner)
                require(a[1] != b[1] and b in table and b not in used, f"Invalid partner {b}")
                used.add(b)
                score = .5 * (score + table[b])
                paired += 1
            values[i, j, :3] = score
    values[:, :, 3] = values[:, :, :3].mean(axis=2)
    require(paired == 19666 and len(used) == 70500+paired, "Pair count mismatch")
    return values, paired


def export(out, blocks, base_name, base, quality):
    # Preserve each baseline's order for ties, including historical source edits.
    previous = np.argsort(-base, kind="stable")
    plans = [(base_name + "_base", None, "identity", 0.)]
    for head in HEADS:
        plans.extend((f"{base_name}_{head}{pct:02}", head, "linear", pct/100)
                     for pct in (5, 15, 30, 50))
        plans.append((f"{base_name}_{head}mul30", head, "exponential", .3))
    for label, head, mode, alpha in plans:
        scores = base
        if head is not None:
            q = quality[:, :, HEADS.index(head)]
            scores = ((1-alpha)*base + alpha*q if mode == "linear"
                      else base * np.exp(-alpha * (1-q)))
        rel = np.argsort(-np.take_along_axis(scores, previous, axis=1), kind="stable")
        order = np.take_along_axis(previous, rel, axis=1)
        sorted_scores = np.take_along_axis(scores, order, axis=1)
        require(np.all(np.diff(sorted_scores, axis=1) <= 0), "Non-monotone scores")
        path = out / label / STOCK
        path.parent.mkdir()
        digest = sha256()
        with path.open("xb") as f:
            for row, indices, values in zip(blocks, order.tolist(), sorted_scores.tolist(), strict=True):
                dets = [dict(row["coco"][j], score=s) for j, s in zip(indices, values, strict=True)]
                item = dict(image_id=row["image_id"], native_ranks=RANKS, coco=dets,
                            origin_seed_rank_query=[row[ORIGIN][j] for j in indices],
                            paired_seed_rank_query=[row[PARTNER][j] for j in indices])
                line = (json.dumps(item, separators=(",", ":"), allow_nan=False)+"\n").encode()
                f.write(line)
                digest.update(line)
        result = dict(sha256=digest.hexdigest(), detections=scores.size, baseline=base_name,
                      head=head, mode=mode, alpha=alpha, scores=summary(sorted_scores),
                      changed_scores=int(np.count_nonzero(base != scores)),
                      moved_ranks=int(np.count_nonzero(order != previous)))
        print(label, result["changed_scores"], result["moved_ranks"], flush=True)
        yield label, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("extra", "prior", "work", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    blocks, baselines, edits = historical(a.extra, a.prior)
    roster = {r["image_id"] for r in blocks}
    table, inputs = {}, {}
    for seed in (5202, 5203):
        data, receipt = query_table(a.extra, a.work, seed, roster)
        table.update(data)
        inputs[str(seed)] = receipt
    quality, paired = transfer(blocks, table)
    a.out.mkdir(parents=True, exist_ok=False)
    report = dict(images=len(roster), detections=70500, paired=paired, single=70500-paired,
                  split="dev", historical_sha256=PINS, inputs=inputs,
                  source_selection=COMBO, source_score_edits=edits, exact_source_replay=True,
                  quality={h:summary(quality[:, :, i]) for i, h in enumerate(HEADS)},
                  linear="(1-alpha)*score + alpha*quality",
                  exponential="score * exp(-alpha*(1-quality))",
                  pairing="Mean of available sides, avg is the mean of three heads",
                  selection="Fixed grid only. No annotations, scoring or selection in this step.",
                  score_order="Summary hashes use little-endian float64 in each output order. "
                              "Quality hashes use the original agree75 order.",
                  arms={})
    for name, scores in baselines.items():
        report["arms"].update(export(a.out, blocks, name, scores, quality))
    (a.out / "export.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                       encoding="utf-8")


if __name__ == "__main__":
    main()
