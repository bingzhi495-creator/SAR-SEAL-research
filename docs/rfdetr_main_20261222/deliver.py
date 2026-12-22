"""Export one verified DEV705 native prediction file as a COCO segmentation array.

python deliver.py --root ROOT --file STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl \
    --sha256 HEX --out predictions_PRIVATE.json --receipt receipt.json --name TAG
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rfdetr_geofield_20261221/real"))
import metrics as m


METRICS = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AP90", "AR100")


def deliver(a):
    m.require(a.name.strip() and not any(c in a.name for c in "/\\:\r\n"),
              "Use a display tag without paths")
    expected = a.sha256.lower()
    m.require(re.fullmatch("[0-9a-f]{64}", expected) and a.file.is_file() and
              sha256(a.file.read_bytes()).hexdigest() == expected, "Unexpected native file SHA256")
    m.require(a.out.resolve() != a.receipt.resolve() and not a.out.exists() and
              not a.receipt.exists(), "Use two distinct, new output files")

    gt, groups = m.ground_truth(a.root, "dev")
    sizes = {r["id"]: [r["height"], r["width"]] for r in gt["images"]}
    m.require(len(sizes) == 705 and sizes.keys() == groups.keys(), "Invalid DEV705 roster")
    rows, digest = m.predictions(a.file, sizes)
    m.require(digest == expected and rows, "Native file changed or empty")
    for (iid, rank), det in rows.items():
        rle = det["segmentation"]
        m.require(type(iid) is int and type(rank) is int and set(rle) == {"size", "counts"}
                  and isinstance(rle["counts"], str) and rle["counts"].isascii()
                  and rle["counts"], "Expected integer ranks and compressed COCO RLE")

    # m.predictions validates all image IDs, ranks and score order. Insertion
    # order preserves file order and ties. Do not add bbox or query metadata.
    native, matches = m.coco_score(gt, rows)
    detections = list(rows.values())
    payload = (json.dumps(detections, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False) + "\n").encode("utf-8")
    for path in (a.out, a.receipt):
        path.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as stream:
        stream.write(payload)
    data = a.out.read_bytes()
    m.require(data == payload, "COCO export changed on disk")
    loaded = json.loads(data)
    m.require(loaded == detections, "COCO detections or order changed")

    # Recover native keys solely for comparing assignments. All detection
    # fields for this evaluation come from the reloaded COCO file.
    replay, replay_matches = m.coco_score(gt, dict(zip(rows, loaded)))
    m.require(set(native) == set(replay) == set(METRICS) and
              all(isfinite(v[k]) for v in (native, replay) for k in METRICS),
              "Incomplete DEV705 metrics")
    error = max(abs(native[k] - replay[k]) for k in METRICS)
    m.require(error <= 1e-9 and matches == replay_matches, "COCO replay differs from native")
    receipt = dict(name=a.name, split="DEV705", images=len(sizes), annotations=len(gt["annotations"]),
                   detections=len(loaded), stock_sha256=digest, coco_sha256=sha256(data).hexdigest(),
                   coco_bytes=len(data), gt_sha256=m.DEV_SHA, pycocotools=version("pycocotools"),
                   evaluation="COCO segm", max_dets=100, units="percent",
                   exact_detections_and_order=True, exact_matches_at_50=True,
                   max_abs_difference=error, metrics={k: replay[k] for k in METRICS})
    with a.receipt.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "file", "out", "receipt"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--name", required=True)
    print(json.dumps(deliver(parser.parse_args()), ensure_ascii=False, allow_nan=False))
