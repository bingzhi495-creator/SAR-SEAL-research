"""Collect equal-size, paired ship/weak-water windows from historical focused Sentinel-1 imagery."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import zlib

import numpy as np
from scipy.stats import rankdata
import tifffile

from archive import HERE, REVISION, extract, index, write_atomic


def key(name):
    return hashlib.sha256(("OSSDD public source cohort v1|" + name).encode()).digest()


def read_member(cache, members, folder, tile, extension):
    path = f"{folder}/{folder}_{tile}.{extension}"
    row = members[path]
    dest = cache / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        write_atomic(dest, extract(row))
    data = dest.read_bytes()
    if len(data) != row.file_size or zlib.crc32(data) != row.CRC:
        raise ValueError("Staged member does not match the author's archive")
    return data


def anchors(tile, annotation):
    lines = [line.split() for line in annotation.decode("utf8").splitlines() if line.strip()]
    assert int(lines[0][0]) == len(lines) - 1
    boxes = [tuple(map(int, line[1:])) for line in lines[1:]]
    assert all(len(box) == 6 and 0 <= box[0] <= box[2] <= 700 and 0 <= box[1] <= box[3] <= 700 for box in boxes)
    positives = []
    for *_, x, y in sorted(boxes, key=lambda b: key(f"{tile}|pos|{b}")):
        if 32 <= x <= 668 and 32 <= y <= 668 and all(max(abs(x-a), abs(y-b)) >= 64 for a,b in positives):
            positives.append((x,y))
        if len(positives) == 2:
            break
    negatives = []
    uniform = [(x,y) for x in range(48,668,48) for y in range(48,668,48)]
    for x,y in sorted(uniform, key=lambda p:key(f"{tile}|neg|{p}")):
        if any(x1-64 <= x <= x2+64 and y1-64 <= y <= y2+64 for x1,y1,x2,y2,_,_ in boxes):
            continue
        if all(max(abs(x-a),abs(y-b)) >= 64 for a,b in negatives):
            negatives.append((x,y))
        if len(negatives) >= len(positives):
            break
    n = min(len(positives), len(negatives))
    return [(x,y,1) for x,y in positives[:n]] + [(x,y,0) for x,y in negatives[:n]]


def normalized(image, x, y):
    chip = image[y-32:y+32, x-32:x+32]
    assert chip.shape == (64,64) and np.isfinite(chip).all()
    power = np.square(np.maximum(chip.astype(np.float64), 0.0))
    pooled = power.reshape(32,2,32,2).mean((1,3))
    return ((rankdata(pooled, method="average").reshape(32,32)-1)/1023).astype(np.float32)


def measure(args):
    files = index(args.cache)
    with (args.cache / "metadata.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    all_splits, by_group = defaultdict(set), defaultdict(list)
    for r in rows:
        code, _ = r["file_name"].split("_",1)
        all_splits[code].add(r["split"])
        if r["split"] == "train" and float(r["land_fraction"]) == 0:
            by_group[code].append(r["file_name"][:-4])
    catalog = json.loads((HERE / "catalogue.json").read_text())["prefixes"]
    chosen = {code: sorted(tiles,key=key)[:12] for code,tiles in by_group.items()
              if all_splits[code] == {"train"} and len(catalog[code]["products"]) == 1}
    date_list = sorted({catalog[k]["dates"][0] for k in chosen})
    holdout = set(date_list[3::4])
    assert len(holdout) >= 2 and len(date_list) - len(holdout) >= 3
    roster = [(code, tile) for code in sorted(chosen) for tile in chosen[code]]
    def sample(item):
        code, tile = item
        ann = read_member(args.cache, files, "Metadata_aabb", tile, "txt")
        positions = anchors(tile, ann)
        if not positions:
            return []
        windows = {}
        for pol in ("VH","VV"):
            data = read_member(args.cache, files, "Chip_"+pol, tile, "tif")
            image = tifffile.imread(BytesIO(data))
            assert image.shape == (700,700) and image.dtype == np.float32
            windows[pol] = [normalized(image,x,y) for x,y,_ in positions]
        date = catalog[code]["dates"][0]
        return [(windows["VH"][i], windows["VV"][i], label, date, code, tile,
                 "holdout" if date in holdout else "train") for i,(_,_,label) in enumerate(positions)]
    with ThreadPoolExecutor(args.workers) as workers:
        groups = list(workers.map(sample, roster))
    examples = [row for group in groups for row in group]
    vh, vv, labels, dates, acq, tiles, splits = map(np.asarray, zip(*examples))
    assert len(np.unique(tiles)) == sum(bool(g) for g in groups)
    # Identical windows in different source dates would compromise the split.
    digest = {subset:{hashlib.sha256(x.tobytes()).digest() for x,s in zip(vh,splits) if s==subset}
              for subset in ("train","holdout")}
    assert not digest["train"] & digest["holdout"]
    buffer = BytesIO()
    np.savez_compressed(buffer, images=vh[:,None], images_vv=vv[:,None],
                        labels=labels.astype(np.uint8), dates=dates, acquisitions=acq, tile_ids=tiles, split=splits)
    write_atomic(args.cache.parent / "source.npz", buffer.getvalue())
    counts = {s:dict(windows=int((splits==s).sum()), ships=int(labels[splits==s].sum()),
                     weak_water=int((labels[splits==s]==0).sum()), dates=sorted(set(dates[splits==s])),
                     prefixes=len(set(acq[splits==s])), tiles=len(set(tiles[splits==s]))) for s in ("train","holdout")}
    report=dict(author_revision=REVISION, central_directory_members=len(files),metadata_rows=len(rows),
                archive_chip_rows_by_split=dict(Counter(r["split"] for r in rows)),distinct_filename_prefixes=len(all_splits),
                prefixes_in_more_than_one_archive_split=sum(len(x)>1 for x in all_splits.values()),
                eligible_prefixes=len(chosen),selected_tiles=len(roster),retained_tiles=len(set(tiles)),
                full_dual_polarization_images_read_per_channel=len(set(tiles)),class_counts=counts,
                source_vh_exact_windows_shared_across_splits=0,source_npz_shape=list(vh[:,None].shape))
    (HERE/"admission.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(counts))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    measure(p.parse_args())
