"""Image-only audit for HRSID JPG. Never reads COCO annotations or predictions.

python -I -B -X utf8 split_audit.py --root HRSID_JPG --work LISTS \
    --published PUBLISHED_CODE --out results/split_audit.json

Read only the constants from published data.py and evaluate.py via ast.
All counts are aggregate. The two axes in the filename are used symmetrically.
A prefix is a naming convention, not independently verified acquisition identity.
"""
import argparse
import ast
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, product
import json
import os
from pathlib import Path, PurePosixPath
import re
import time
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import cv2
import numpy as np


SPLITS = ("train", "val", "test")
WINDOW = re.compile(r"P\d{4}_(\d+)_(\d+)_(\d+)_(\d+)\.jpg")
OPAQUE = re.compile(r"P\d{4}_\d+\.jpg")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def constants(path):
    result = {}
    raw = path.read_bytes()
    for node in ast.parse(raw.decode("utf-8-sig")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            key = getattr(node.targets[0], "id", "")
            if key in ("NAMES", "COUNT", "SPLITS", "PREFIXES"):
                result[key] = ast.literal_eval(node.value)
    return result, sha256(raw).hexdigest()


def ordered_digest(names):
    return sha256("\n".join(sorted(names)).encode("utf8")).hexdigest()


def prefix(name):
    return name.split("_", 1)[0]


def prefixes(names):
    return {prefix(n) for n in names}


def checked_rosters(work, published):
    data, d_hash = constants(published / "data.py")
    ev, e_hash = constants(published / "evaluate.py")
    files = {}
    for part in SPLITS:
        lines = (work / f"rs_{part}.txt").read_text(encoding="utf-8-sig").splitlines()
        names = [line.split()[0] for line in lines if line.strip()]
        require(len(names) == len(set(names)) == data["COUNT"][part], "Roster count")
        require(ordered_digest(names) == data["NAMES"][part], "Roster SHA256")
        files[part] = set(names)
    all_names = set.union(*files.values())
    require(len(all_names) == 5604, "Cross-split filename reuse")
    development = files["train"] | files["val"]
    for part in ("val", "dev"):
        pref = {"P%04d" % n for n in ev["PREFIXES"][part]}
        selected = {n for n in development if prefix(n) in pref}
        require(prefixes(selected) == pref, "Source prefix mismatch")
        if part == "val":
            require(selected == files["val"], "VAL mismatch")
        else:
            files[part] = selected
    for part in ("val", "dev", "test"):
        count, _, groups, digest = ev["SPLITS"][part]
        require((len(files[part]), len(prefixes(files[part])), ordered_digest(files[part]))
                == (count, groups, digest), "Independent roster check")
    files["fit"] = development - files["dev"]
    common = files["dev"] & files["val"]
    comparison = {
        "counts": {old: {part: len(files[old] & files[part]) for part in ("train", "val")}
                   for old in ("fit", "dev")},
        "shared_dev_val_images_by_prefix": dict(sorted(Counter(map(prefix, common)).items())),
        "shared_dev_val_sorted_names_sha256": ordered_digest(common),
        "basis": "DEV and FIT are old chip names mapped to JPG suffixes, not comparisons of PNG and JPEG pixels.",
    }
    return files, all_names, comparison, {"data.py": d_hash, "evaluate.py": e_hash}


def windows(names):
    boxes = {}
    for n in names:
        item = WINDOW.fullmatch(n)
        if item is None:
            require(OPAQUE.fullmatch(n), "Unrecognized filename")
            continue
        p, q, r, s = map(int, item.groups())
        require(q-p == s-r == 800, "Invalid chip coordinates")
        boxes[n] = (p, r)
    return boxes


def read_gray(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    require(img is not None and img.shape == (800, 800) and img.dtype == np.uint8,
            "Unexpected JPEG dimensions or decode failure")
    return img.tobytes()


def image_hashes(root, expected):
    jpeg, gray, index, archives = {}, {}, {}, {}
    with ExitStack() as stack:
        for j in (1, 2):
            name = "JPEGImages%d.zip" % j
            archive = stack.enter_context(ZipFile(root / name))
            members = [r for r in archive.infolist() if r.filename.lower().endswith(".jpg")]
            archives[name] = dict(images=len(members), bytes=sum(r.file_size for r in members))
            for r in members:
                base = PurePosixPath(r.filename).name
                require(base in expected and base not in index, "Unexpected or repeated member")
                index[base] = (archive, r)
        require(index.keys() == expected, "ZIP inventory differs from rosters")

        def payload(n):
            z, row = index[n]
            return z.read(row)

        for i, n in enumerate(sorted(expected), 1):
            data = payload(n)
            jpeg[n] = sha256(data).hexdigest()
            gray[n] = sha256(read_gray(data)).hexdigest()
            if i % 1000 == 0:
                print("decoded", i, flush=True)
        # Hashing is only a grouping step. Confirm every collision by comparing
        # the entire source bytes or all 640,000 decoded gray values.
        for hashes, transform in [(jpeg, bytes), (gray, read_gray)]:
            groups = defaultdict(list)
            for n, key in hashes.items():
                groups[key].append(n)
            for names in groups.values():
                if len(names) > 1:
                    first = transform(payload(names[0]))
                    require(all(transform(payload(n)) == first for n in names[1:]),
                            "Digest collision or image changed during audit")
    return jpeg, gray, archives


def group_by(names, key):
    table = defaultdict(set)
    for n in names:
        table[key(n)].add(n)
    return table


def duplicates(left, right, hashes, same):
    lhs = group_by(left, hashes.__getitem__)
    rhs = lhs if same else group_by(right, hashes.__getitem__)
    groups = pairs = nleft = nright = 0
    for key in lhs.keys() & rhs.keys():
        m, n = len(lhs[key]), len(rhs[key])
        if same and m < 2:
            continue
        groups += 1
        pairs += m * (m-1) // 2 if same else m * n
        nleft += m
        nright += n
    return dict(groups=groups, pairs=pairs, left_images=nleft, right_images=nright)


def spatial(left, right, boxes, same):
    a = group_by(left, prefix)
    b = a if same else group_by(right, prefix)
    shared = a.keys() & b.keys()
    lhs, rhs = set(), set()
    overlapping = set()
    checked = unknown = hits = 0
    fractions = (25, 50, 75, 100)
    thresholds = {str(t): 0 for t in fractions}
    for p in shared:
        pairs = combinations(a[p], 2) if same else product(a[p], b[p])
        for x, y in pairs:
            if x not in boxes or y not in boxes:
                unknown += 1
                continue
            checked += 1
            u, v = boxes[x]
            j, k = boxes[y]
            area = max(0, 800-abs(u-j)) * max(0, 800-abs(v-k))
            if area == 0:
                continue
            hits += 1
            lhs.add(x)
            rhs.add(y)
            overlapping.add(p)
            for t in fractions:
                thresholds[str(t)] += int(100 * area >= t * 800 * 800)
    if same:
        lhs = rhs = lhs | rhs
    return dict(shared_prefixes=len(shared), prefixes_with_spatial_overlap=len(overlapping),
                left_images_in_shared_prefixes=sum(len(a[p]) for p in shared),
                right_images_in_shared_prefixes=sum(len(b[p]) for p in shared),
                eligible_same_prefix_pairs=checked, unknown_same_prefix_pairs=unknown,
                overlapping_pairs=hits, left_images_with_overlap=len(lhs), right_images_with_overlap=len(rhs),
                pairs_at_least_percent_of_one_chip=thresholds)


def audit(args):
    start = time.perf_counter()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    files, all_names, comparison, code = checked_rosters(args.work, args.published)
    xy = windows(all_names)
    jpeg, gray, parts = image_hashes(args.root, all_names)
    summary = {}
    for label, names in files.items():
        missing = names - xy.keys()
        summary[label] = dict(images=len(names), prefixes=len(prefixes(names)),
                              with_coordinates=len(names)-len(missing),
                              missing_coordinates_by_prefix=dict(sorted(Counter(map(prefix, missing)).items())),
                              sorted_names_sha256=ordered_digest(names),
                              unique_jpeg=len({jpeg[n] for n in names}),
                              unique_gray=len({gray[n] for n in names}))
    pairs = {}
    for pipeline in (SPLITS, ("fit", "dev", "test")):
        for x, y in combinations_with_replacement(pipeline, 2):
            a, b = files[x], files[y]
            pair = x + "__" + y
            if pair in pairs:
                continue
            pairs[pair] = dict(jpeg=duplicates(a, b, jpeg, x == y),
                               gray=duplicates(a, b, gray, x == y),
                               spatial=spatial(a, b, xy, x == y))
    result = dict(
        scope="Image-only audit of HRSID JPG. No annotations, weights, scores or predictions read.",
        sources=code, archives=parts, population=dict(images=len(all_names), prefixes=len(prefixes(all_names)),
            with_coordinates=len(xy), unique_jpeg=len(set(jpeg.values())), unique_gray=len(set(gray.values()))),
        summary=summary, old_vs_new=comparison, pairs=pairs,
        identity="SHA256 groups, then exact bytes. Gray uses OpenCV IMREAD_GRAYSCALE at 800 x 800, uint8.",
        spatial="Same prefix and positive area intersection of the two [start,end) axes. "
                "Unknown coordinate pairs excluded. Thresholds divide by 800 x 800, not union area.",
        counting="Cross-set pairs are counted once. Within-set pairs are unordered, excluding self. "
                 "Within-set left and right counts both report all distinct participating images.",
        limits="Prefix equality does not prove scene identity. Different prefixes may cover the same locations. "
               "Geometric intersection does not show shared instances or quantify evaluation bias. "
               "No decoded-RGB equivalence or label agreement is inferred.",
        software=dict(opencv=cv2.__version__, numpy=np.__version__, threads=cv2.getNumThreads()),
        seconds=round(time.perf_counter()-start, 3))
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["population"], result["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work", "published", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    audit(parser.parse_args())
