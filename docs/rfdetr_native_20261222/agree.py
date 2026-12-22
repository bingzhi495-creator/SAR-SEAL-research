"""Six-forward DEV705 ablation of dual-donor boundary edits. CPU, no labels.

python -B agree.py --work RF_DINO --prior RF_MAIN --out NEW_DIRECTORY
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from pycocotools import mask
from scipy import ndimage as ndi


STOCK = "STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl"
HISTORICAL = "cb227aff0378353511172c81de2f0409ce30a2c1a3faa204cf76b41a3e37ba7e"
SEEDS = ("5202", "5203")
ARMS = {
    "base": "Byte-identical multi_sar/unique50.",
    "vote1": "Two agreeing donors override the reference in its one-pixel boundary.",
    "strict1": "Vote1 with both scores >= .25, both match IoUs >= .65 and mutual IoU >= .70.",
    "blend25": "Consensus only. Mix 25% mean donor signed distance with 75% reference.",
    "blend40": "Consensus only. Mix 40% mean donor signed distance with 60% reference.",
    "swap4": "Consensus only. Exchange equal counts, at most min(4, area//10) pairs.",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(path, digest):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest, f"Unexpected SHA256 for {path}")
    return data


def read(path, digest):
    result = {}
    for line in checked(path, digest).splitlines():
        row = json.loads(line)
        iid, dets = row["image_id"], row["coco"]
        scores = np.asarray([d["score"] for d in dets], dtype=np.float64)
        require(iid not in result and len(dets) <= 100 and
                np.all((scores >= 0) & (scores <= 1)) and np.all(np.diff(scores) <= 0) and
                all(d["image_id"] == iid and d["category_id"] == 1 and
                    d["segmentation"]["size"] == [800, 800] for d in dets),
                f"Invalid source image {iid} in {path}")
        result[iid] = dets
    require(len(result) == 705, f"Incomplete roster in {path}")
    return result


def match(prior, donor):
    """multiscale.best's unique column, retaining the original donor indices."""
    ids = np.full(len(prior), -1, dtype=np.int64)
    evidence = np.zeros(len(prior))
    overlap = np.zeros(len(prior))
    if not donor:
        return ids, evidence, overlap
    ious = mask.iou([d["segmentation"] for d in prior],
                    [d["segmentation"] for d in donor], [0] * len(donor))
    scores = np.asarray([d["score"] for d in donor])
    weighted = ious * scores[None, :]
    weighted[ious < .50] = 0.
    for i in range(len(prior)):
        j = int(weighted[i].argmax())
        if weighted[i, j] > 0:
            ids[i], evidence[i], overlap[i] = j, weighted[i, j], ious[i, j]
            weighted[:, j] = 0.
    return ids, evidence, overlap


def replay(prior, sources, base):
    # Each donor is consumed in PRIOR order, before the six-forward reranking.
    links = [match(prior, donor) for donor in sources]
    q = np.mean([link[1] for link in links], axis=0)
    scores = .5 * np.asarray([d["score"] for d in prior]) + .5 * q
    order = np.argsort(-scores, kind="stable")
    expected = [dict(prior[i], score=float(scores[i])) for i in order]
    require(expected == base, "Cannot reproduce unique50 membership, scores, masks or stable order")
    return order, links


def distance(x):
    """Interior-positive signed distance in pixels, truncated at 2.5 pixels."""
    # Replicate at the image edge. A three-pixel halo isolates the truncated
    # distance from artificial boundaries, including for an all-constant crop.
    padded = np.pad(x, 3, mode="edge")
    d = ndi.distance_transform_edt(padded) - ndi.distance_transform_edt(~padded)
    d = d[3:-3, 3:-3]
    return np.clip(d - .5 * np.sign(d), -2.5, 2.5)


def policies(old, a, b, strict):
    """Return masks of pixels to toggle, always relative to the unchanged input."""
    edge = ndi.maximum_filter(old, 3, mode="nearest") != ndi.minimum_filter(old, 3, mode="nearest")
    vote = edge & (a == b) & (a != old)
    if not vote.any():
        return {}
    edits = {"vote1": vote}
    if strict:
        edits["strict1"] = vote
    # Both donors must support the same sign. An exact tie keeps the original.
    strength = .5 * (np.abs(distance(a)) + np.abs(distance(b)))
    original = np.abs(distance(old))
    for tag, weight in (("blend25", .25), ("blend40", .40)):
        edits[tag] = vote & (weight * strength > (1 - weight) * original)
    # Select the strongest additions and deletions independently. Stable ties
    # follow row-major pixel order. An empty side forces zero exchanges.
    def ranked(select):
        ids = np.flatnonzero(select)
        return ids[np.argsort((original - strength).ravel()[ids], kind="stable")]
    add, drop = ranked(vote & ~old), ranked(vote & old)
    k = min(4, int(old.sum()) // 10, len(add), len(drop))
    if k:
        swap = np.zeros(old.shape, dtype=bool)
        swap.flat[add[:k]] = True
        swap.flat[drop[:k]] = True
        edits["swap4"] = swap
    return edits


def refine(det, donors, overlaps):
    rle = det["segmentation"]
    left, right = (d["segmentation"] for d in donors)
    if rle == left or rle == right:
        return {}
    strict = (min(overlaps) >= .65 and min(d["score"] for d in donors) >= .25 and
              mask.iou([left], [right], [0])[0, 0] >= .70)
    x, y, w, h = map(int, mask.toBbox(rle))
    # Full reference extent, one pixel for candidate edits and three for EDT.
    crop = np.s_[max(0, y-4):y+h+4, max(0, x-4):x+w+4]
    canvas = mask.decode(rle)
    old = canvas[crop].astype(bool)
    a, b = (mask.decode(t)[crop].astype(bool) for t in (left, right))
    changed = {}
    area = int(old.sum())
    for tag, flip in policies(old, a, b, strict).items():
        if not flip.any():
            continue
        added = int(np.count_nonzero(flip & ~old))
        deleted = int(np.count_nonzero(flip & old))
        if area + added == deleted:
            continue
        new = old ^ flip
        require(np.all((new[flip] == a[flip]) & (new[flip] == b[flip])), "Donor veto violated")
        require(tag != "swap4" or added == deleted <= min(4, area // 10), "Area changed")
        canvas[crop] = new
        encoded = mask.encode(np.asfortranarray(canvas))
        require(int(mask.area(encoded)) == area + added - deleted, "Unexpected RLE area")
        encoded["counts"] = encoded["counts"].decode("ascii")
        changed[tag] = (encoded, added, deleted)
    return changed


def encode(row):
    return (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def export(out, prior, sources, raw, meta):
    arms = {name: dict(rule=rule, detections=0, changed=0, added=0, deleted=0)
            for name, rule in ARMS.items()}
    stats = dict(images=0, matched_both=0, moved=0)
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        streams = {}
        for tag in ARMS:
            folder = out / tag
            folder.mkdir()
            streams[tag] = stack.enter_context((folder / STOCK).open("xb"))
        ids = list(prior)
        for n, line in enumerate(raw.splitlines(keepends=True)):
            row = json.loads(line)
            iid, base = row["image_id"], row["coco"]
            require(n < len(ids) and iid == ids[n] and len(base) == 100 and
                    row["native_ranks"] == list(range(1, 101)), f"Bad six-forward roster {iid}")
            donors = [source[iid] for source in sources]
            order, links = replay(prior[iid], donors, base)
            stats["images"] += 1
            stats["moved"] += int(np.count_nonzero(order != np.arange(100)))
            outputs = {tag: list(base) for tag in ARMS}
            for rank, i in enumerate(order):
                a, b = (link[0][i] for link in links)
                if a < 0 or b < 0:
                    continue
                stats["matched_both"] += 1
                changes = refine(base[rank], (donors[0][a], donors[1][b]),
                                 (links[0][2][i], links[1][2][i]))
                for tag, (rle, add, drop) in changes.items():
                    outputs[tag][rank] = dict(base[rank], segmentation=rle)
                    arms[tag]["changed"] += 1
                    arms[tag]["added"] += add
                    arms[tag]["deleted"] += drop
            for tag, dets in outputs.items():
                require(len(dets) == len(base) and all(
                    old is new or dict(new, segmentation=old["segmentation"]) == old
                    for old, new in zip(base, dets)), f"{tag} changed candidate metadata")
                streams[tag].write(line if tag == "base" else encode(dict(row, coco=dets)))
                arms[tag]["detections"] += len(dets)
            if (n+1) % 100 == 0:
                print(n+1, stats["matched_both"], flush=True)
    ref = meta["arms"]["unique50"]
    require(stats["images"] == len(prior) == 705 and stats["moved"] == ref["moved"],
            "Six-forward replay mismatch")
    for tag, info in arms.items():
        require(info["detections"] == 70500, "Candidate count changed")
        info["sha256"] = sha256((out / tag / STOCK).read_bytes()).hexdigest()
        print(tag, info["changed"], info["added"], info["deleted"], flush=True)
    require(arms["base"]["sha256"] == ref["sha256"], "Zero-edit replay mismatch")
    report = dict(split="dev", original=meta["original"], baseline=ref["sha256"],
                  inputs=meta["inputs"], arms=arms, **stats)
    with (out / "export.json").open("xb") as f:
        f.write(encode(report))


def run(args):
    folder = args.work / "multi_sar"
    meta = json.loads((folder / "export.json").read_bytes())
    require(meta["original"] == HISTORICAL and set(meta["inputs"]) == set(SEEDS)
            and meta["images"] == 705 and meta["split"] == "dev", "Unexpected multi_sar inputs")
    prior = read(args.prior / "joint/plain50_ps30" / STOCK, HISTORICAL)
    sources = []
    for seed in SEEDS:
        spec = meta["inputs"][seed]
        require(spec["case"] == "sar624" and spec["arm"] == "dev", "Wrong donor")
        src = read(args.work / seed / "sar624/dev" / STOCK, spec["sha256"])
        require(src.keys() == prior.keys(), "Donor image mismatch")
        sources.append(src)
    raw = checked(folder / "unique50" / STOCK, meta["arms"]["unique50"]["sha256"])
    export(args.out, prior, sources, raw, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "prior", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
