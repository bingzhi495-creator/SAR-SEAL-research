"""Fixed exploratory NORA decision rules on closed ROH point scores.

The primary comparison is DEV705 mask AP. Selection on this set is descriptive.
There is no new optimization, no confidence filtering and no reranking.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from pycocotools import mask

STOCK = "STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl"
SINGLE = ("su5217", "su5218", "su5219")
GRID = ("raw", *SINGLE, "mean4", "mean8", "mean16", "mean24", "meanF", "six8",
        "free2k", "free45", "free50", "free55")
GT = "HRSID_OFFICIAL_PNG_DEV705_AUDIT_ACTUAL_PRIVATE_20261109_01/DEV_ORIGINAL_GT_PRIVATE.json"


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def checked(path, sha):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == sha, path.name)
    return raw


def transitions(rle):
    """COCO differential runs to the set of column-major binary transitions."""
    runs, positions = [], set()
    count = shift = total = 0
    for c in rle["counts"]:
        val = ord(c)-48
        count |= (val & 31) << shift
        shift += 5
        if val & 32:
            continue
        if val & 16:
            count -= 1 << shift
        if len(runs) > 2:
            count += runs[-2]
        require(count >= 0 and (count or not runs), "Canonical runs")
        runs.append(count)
        total += count
        positions.add(total)
        count = shift = 0
    require(shift == 0 and total == 640000 and rle["size"] == [800, 800], "Native canvas")
    return positions


def edit(orig, boundaries, add, drop, area, validate):
    """Toggling one pixel toggles its two run boundaries, including adjacent flips."""
    positions = boundaries.copy()
    for point in add + drop:
        y, x = divmod(point, 800)
        offset = x*800 + y
        positions.symmetric_difference_update((offset, offset+1))
    positions.add(640000)
    locations = sorted(positions)
    lengths = [b-a for a, b in zip([0]+locations, locations)]
    result = mask.frPyObjects([dict(size=[800, 800], counts=lengths)], 800, 800)[0]
    require(int(mask.area(result)) == area+len(add)-len(drop)
            and int(mask.area(mask.merge([orig, result], intersect=True))) == area-len(drop),
            "Added, dropped and retained pixel counts")
    if validate:
        raster = mask.decode(orig)
        raster.flat[np.asarray(add, dtype=np.int64)] = 1
        raster.flat[np.asarray(drop, dtype=np.int64)] = 0
        require(np.array_equal(raster, mask.decode(result)), "Dense and sparse edit parity")
    return dict(size=result["size"], counts=result["counts"].decode("ascii"))


def policies(coords, probs, area, names):
    """Independent add/drop orders. Stable pair ordinals break ties except in free ordering."""
    ordinal = np.arange(len(coords))
    small = probs[:, :3].mean(axis=1)
    max8 = min(8, area//10, len(coords))
    for name in names:
        if name == "raw":
            continue
        q = probs[:, SINGLE.index(name)] if name in SINGLE else (
            probs.mean(axis=1) if name == "six8" else small)
        cap = min(int(name[4:]), area//10, len(coords)) if name in ("mean4", "mean16", "mean24") else max8
        a = np.lexsort((ordinal, -q[:, 0]))[:cap]
        d = np.lexsort((ordinal, q[:, 1]))[:cap]
        k = int(np.count_nonzero(q[a, 0] > q[d, 1]))
        if name == "meanF":
            k = min(cap, int(np.count_nonzero(q[:, 0] > q[:, 1])))
        if name.startswith("free"):
            t = 0.5 if name == "free2k" else int(name[4:])/100
            gain = np.column_stack((q[:, 0]-np.float32(t), np.float32(t)-q[:, 1])).reshape(-1)
            order = np.lexsort((coords.reshape(-1), -gain))
            chosen = order[:2*k] if name == "free2k" else order[gain[order] > 0][:2*cap]
            a = chosen[chosen % 2 == 0]//2
            d = chosen[chosen % 2 == 1]//2
        else:
            a, d = a[:k], d[:k]
        yield name, tuple(sorted(coords[a, 0].tolist())), tuple(sorted(coords[d, 1].tolist()))


def one_image(task):
    root, i, line, sha, names = task
    row = json.loads(line)
    raw = checked(root/"points"/f"{i:03d}.npz", sha)
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        require(row["image_id"] == int(data["image_id"]), "Native point image")
        ranks, offsets = data["ranks"], data["offsets"]
        coords, probs = data["coords"], data["probs"]
    require(len(ranks)+1 == len(offsets) and int(offsets[-1]) == len(coords) == len(probs)
            and np.isfinite(probs).all(), "Cache dimensions")
    lookup = dict(zip(row["native_ranks"], row["coco"], strict=True))
    changes = {name: {} for name in names}
    stats = {name: Counter() for name in names}
    for j, rank in enumerate(ranks.tolist()):
        rle = lookup[rank]["segmentation"]
        area = int(mask.area(rle))
        require(32 <= area < 1024, "Area eligibility")
        edge = transitions(rle)
        span = slice(offsets[j], offsets[j+1])
        memo = {}
        for name, add, drop in policies(coords[span], probs[span], area, names):
            if add or drop:
                key = (add, drop)
                if key not in memo:
                    memo[key] = edit(rle, edge, add, drop, area, i % 100 == 1 and j == 0)
                changes[name][rank] = memo[key]
                stats[name].update(edited=1, adds=len(add), drops=len(drop),
                                   changed_area=int(len(add) != len(drop)))
    return changes, stats


def write_predictions(a, names, source):
    root = a.folder
    native = checked(root/STOCK, source["stock_sha256"]).splitlines()
    require(len(native) == len(source["point_sha256"]) == 705, "Fixed population")
    tasks = [(root, i, row, h, names) for i, (row, h) in
             enumerate(zip(native, source["point_sha256"], strict=True), 1)]
    totals = {name: Counter() for name in names}
    started = time.monotonic()
    with ExitStack() as stack:
        files = {}
        for name in names:
            folder = root/name
            folder.mkdir(exist_ok=True)
            require(not (folder/STOCK).exists(), "Existing output " + name)
            files[name] = stack.enter_context((folder/(STOCK+".part")).open("wb"))
        with ProcessPoolExecutor(a.workers) as pool:
            for i, (changes, stats) in enumerate(pool.map(one_image, tasks), 1):
                row = json.loads(native[i-1])
                for name in names:
                    mods = changes[name]
                    coco = [dict(c, segmentation=mods[r]) if r in mods else c
                            for r, c in zip(row["native_ranks"], row["coco"], strict=True)]
                    files[name].write((json.dumps(dict(row, coco=coco), separators=(",", ":"),
                                                   allow_nan=False)+"\n").encode())
                    totals[name].update(stats[name])
                if i%100 == 0 or i == 705:
                    print(i, round(time.monotonic()-started, 2), flush=True)
    for name in names:
        (root/name/(STOCK+".part")).rename(root/name/STOCK)
        if name in SINGLE and source["original"]:
            prior = a.old/"5202/nora"/("base_"+name[2:])/STOCK
            require([json.loads(v) for v in prior.read_bytes().splitlines()] ==
                    [json.loads(v) for v in (root/name/STOCK).read_bytes().splitlines()],
                    "Original single-head native score and RLE parity")
    return totals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "folder"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--names", nargs="+", choices=GRID, default=GRID)
    a = p.parse_args()
    require(len(a.names) == len(set(a.names)), "Distinct arms")
    source = json.loads((a.folder/"points.json").read_bytes())
    report = dict(names=a.names, counts=source["counts"], stock_sha256=source["stock_sha256"],
                  original=source["original"], heads=source["heads"])
    (a.folder/"grid.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    report["edits"] = write_predictions(a, a.names, source)
    report["predictions"] = {k: sha256((a.folder/k/STOCK).read_bytes()).hexdigest() for k in a.names}
    (a.folder/"predictions.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
