"""Whole-image overlap for the realized HRSID, PSeg-SSDD and Instance-RSDD splits.

Reads fixed JPEGs and image-only rosters. Does not open training files,
predictions, checkpoints or masks. Outputs aggregate counts and hashes only.
"""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import argparse
import json
import sys

HERE = Path(__file__).resolve().parent
PRE = HERE.parent / "sar_transfer_20261223"
sys.path.insert(0, str(PRE))
import overlap

SPLITS = ("train", "val", "test")
SIZES = {"PSeg": (742, 160, 232), "RSDD": (2736, 74, 740), "HRSID": (3090, 552, 1962)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def targets(root, tag):
    record = HERE / "results" / ("split_" + tag + ".json")
    audit = overlap.read(record)
    assert audit["name"] == tag
    frames, groups = {}, {}
    claimed = set()
    for split in SPLITS:
        expected = audit["splits"][split]
        file = root / (split + "_images.json")
        assert digest(file) == expected["roster"]
        rows = overlap.read(file)
        assert len(rows) == expected["images"]
        if tag == "rsdd":
            groups[split] = {r["acquisition_group"] for r in rows}
            assert len(groups[split]) == expected["acquisition_groups"]
        thumb = sha256()
        block = {}
        for r in rows:
            name = r["file_name"]
            assert Path(name).name == name and name not in claimed
            claimed.add(name)
            raw = (root / "images" / name).read_bytes()
            thumb.update(sha256(raw).digest())
            block[name] = overlap.fingerprints(raw, (r["height"], r["width"]))
        assert thumb.hexdigest() == expected["jpg"]
        frames[split] = block
        print(tag, split, len(block), flush=True)
    ref = dict(split_record=digest(record))
    if groups:
        common = {a + "_" + b: len(groups[a] & groups[b]) for a, b in combinations(SPLITS, 2)}
        assert common == audit["acquisition_overlap"]
        ref["acquisition_overlap"] = common
    return frames, ref


def compare(groups):
    within = {name: {kind: overlap.describe(freq) for kind, freq in table.items()}
              for name, table in groups.items()}
    pairs = {}
    for left, right in combinations(groups, 2):
        pairs[left + "__" + right] = {
            kind: overlap.intersection(groups[left][kind], groups[right][kind])
            for kind in ("jpeg", "gray", "rgb")
        }
    return dict(within=within, comparisons=pairs)


def main(a):
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled")
    overlap.cv2.setNumThreads(1)
    old = overlap.read(PRE / "results/overlap.json")
    assert digest(Path(overlap.__file__)) == old["source"]
    data = {"PSeg": targets(a.ssdd, "ssdd"), "RSDD": targets(a.rsdd, "rsdd"),
            "HRSID": overlap.hrsid(a.hrsid, a.work)}
    assert data["HRSID"][1] == old["inputs"]["HRSID"]
    rosters, domains, chips = {}, {}, {}
    for tag, (splits, info) in data.items():
        assert tuple(len(splits[k]) for k in SPLITS) == SIZES[tag]
        rosters[tag] = info
        domains[tag] = overlap.counts([r for s in splits.values() for r in s.values()])
        for split in SPLITS:
            chips[tag + "_" + split] = overlap.counts(list(splits[split].values()))
    summary, details = compare(domains), compare(chips)
    assert len(details["comparisons"]) == 36 and len(summary["comparisons"]) == 3
    for key in ("within", "comparisons"):
        for tag, results in details[key].items():
            if tag.startswith("HRSID_"):
                assert results == old["splits"][key][tag]
    total = sum(sum(v) for v in SIZES.values())
    assert total == 10288
    result = dict(source=digest(Path(__file__)), shared_code=old["source"],
                  previous_report=digest(PRE / "results/overlap.json"), opencv=overlap.cv2.__version__,
                  total_images=total, inputs=rosters, datasets=summary, splits=details,
                  scope="Final supervised-training splits, including all 3550 published Instance-RSDD images and 1134 deduplicated PSeg-SSDD images.",
                  check="SHA256 of JPEG bytes and of shape-prefixed OpenCV grayscale / RGB bytes. No crop, resize, approximate match or geographic matching.")
    with a.report.open("x", encoding="utf8", newline="\n") as fp:
        json.dump(result, fp, ensure_ascii=False, allow_nan=False, indent=2)
    for name, stats in summary["within"].items():
        print(name, stats["gray"])
    for key, stats in details["comparisons"].items():
        if any(t["unique"] for t in stats.values()):
            print(key, stats)
    print("VERIFIED", total, digest(a.report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("ssdd", "rsdd", "hrsid", "work", "report"):
        p.add_argument("--" + k, type=Path, required=True)
    main(p.parse_args())
