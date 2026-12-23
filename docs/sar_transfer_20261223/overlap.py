"""Compare exact image payloads and decoded pixels without publishing filenames.

No geometry, scores, network state or optimizer is used. The PSeg development
subset is intentionally nested in train and excluded from dataset totals.
The 74 Instance-RSDD development images are the only train samples inspected.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import struct
import sys
from zipfile import ZipFile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rfdetr_prompt_20261222"))
from data import NAMES, names


def sha(blob):
    return sha256(blob).hexdigest()


def fingerprints(blob, hw=None):
    buf = np.frombuffer(blob, np.uint8)
    assert blob[:2] == b"\xff\xd8"
    gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert gray.shape == rgb.shape[:2] and (hw is None or gray.shape == hw)
    prefix = struct.pack(">II", *gray.shape)
    return dict(jpeg=sha(blob), gray=sha(prefix + gray.tobytes()), rgb=sha(prefix + rgb.tobytes()))


def read(p):
    return json.loads(p.read_bytes())


def hrsid(root, work):
    source = read(HERE.parent / "sar_gain_20261223/results/locked_plan.json")
    rosters = {k: set(names(work, k)) for k in ("train", "val", "test")}
    keep = {n: key for key, ns in rosters.items() for n in ns}
    assert len(keep) == 5604
    out = {k: {} for k in rosters}
    for filename, pin in source["image_zip"].items():
        path = root / filename
        assert sha(path.read_bytes()) == pin
        with ZipFile(path) as z:
            for f in z.infolist():
                name = Path(f.filename).name
                if not name.lower().endswith(".jpg"):
                    continue
                rows = out[keep[name]]
                assert name not in rows
                rows[name] = fingerprints(z.read(f), (800, 800))
    assert all(set(out[k]) == rosters[k] for k in rosters)
    return out, dict(archive=source["image_zip"], rosters=NAMES)


def target(folder, key):
    report = read(HERE / "results" / (key + "_input.json"))
    pin = sha256()
    out = {}
    for split in (("train", "test") if key == "ssdd" else ("dev", "test")):
        source = folder / (split + ".json")
        assert sha(source.read_bytes()) == report["splits"][split]["sha256"]
        out[split] = {}
        for r in read(source)["images"]:
            name = r["file_name"]
            assert name == Path(name).name and name not in out[split]
            blob = (folder / "images" / name).read_bytes()
            out[split][name] = fingerprints(blob, (r["height"], r["width"]))
        assert len(out[split]) == report["splits"][split]["images"]
    rows = {k: v for block in out.values() for k, v in block.items()}
    assert len(rows) == sum(map(len, out.values()))
    for name, hashes in sorted(rows.items()):
        pin.update((name + hashes["jpeg"]).encode("utf8"))
    assert pin.hexdigest() == report["jpg"]
    return out, dict(jpg=report["jpg"])


def counts(rows):
    return {k: Counter(r[k] for r in rows) for k in ("jpeg", "gray", "rgb")}


def describe(c):
    n = sum(c.values())
    return dict(images=n, distinct=len(c), extra_copies=n-len(c),
                repeated_groups=sum(v > 1 for v in c.values()), largest_group=max(c.values()))


def intersection(left, right):
    common = left.keys() & right.keys()
    return dict(unique=len(common), left_images=sum(left[k] for k in common),
                right_images=sum(right[k] for k in common),
                pairs=sum(left[k]*right[k] for k in common))


def main(a):
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled")
    cv2.setNumThreads(1)
    split_counts = {}
    dataset_counts = {}
    provenance = {}
    for dataset, (subsets, ref) in (
        ("PSeg", target(a.ssdd, "ssdd")),
        ("RSDD", target(a.rsdd, "rsdd")),
        ("HRSID", hrsid(a.hrsid, a.work)),
    ):
        provenance[dataset] = ref
        dataset_counts[dataset] = counts([row for s in subsets.values() for row in s.values()])
        if dataset == "PSeg" and a.dev is not None:
            dev = read(a.dev)
            if isinstance(dev, dict):
                dev = dev["images"]
            selected = {t["file_name"] for t in dev}
            assert len(dev) == len(selected) == 160 and selected <= subsets["train"].keys()
            subsets["dev"] = {n: subsets["train"][n] for n in selected}
            provenance[dataset]["dev_roster"] = sha("\n".join(sorted(selected)).encode("utf8"))
        for split, rows in subsets.items():
            split_counts[dataset + "_" + split] = counts(list(rows.values()))

    def compare(groups):
        within = {k: {h: describe(v) for h, v in cs.items()} for k, cs in groups.items()}
        pairs = {}
        for left, right in combinations(groups, 2):
            if {left, right} == {"PSeg_train", "PSeg_dev"}:
                continue
            pairs[left + "__" + right] = {
                h: intersection(groups[left][h], groups[right][h]) for h in groups[left]
            }
        return dict(within=within, comparisons=pairs)

    report = dict(source=sha(Path(__file__).read_bytes()), inputs=provenance,
                  opencv=cv2.__version__, datasets=compare(dataset_counts), splits=compare(split_counts),
                  scope="HRSID JPG full. PSeg full including dev inside train. Instance-RSDD historical train subset and full released test only.",
                  check="Whole JPEG SHA256 and exact shape-prefixed OpenCV uint8 grayscale / RGB hashes. No resize, crop, geospatial or near-duplicate checks.")
    with a.report.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    for k, row in report["datasets"]["within"].items():
        print(k, row["gray"])
    for level in ("datasets", "splits"):
        for k, row in report[level]["comparisons"].items():
            if any(s["unique"] for s in row.values()):
                print(k, row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("ssdd", "rsdd", "hrsid", "work", "dev", "report"):
        p.add_argument("--"+k, type=Path, required=k != "dev")
    main(p.parse_args())
