"""CPU-only evaluation of locked, completed HRSID official PNG predictions.

Run after every prediction has been exported without labels:
python official_score.py --archive PNG.zip --manifest IMAGE_LIST.json \
    --predictions DIR --plan PLAN --pin PLAN_SHA --lock-pin LOCK_SHA --out NEW_SUMMARY.json

DIR/lock.json contains {"arms":{"tag":{"file":"tag/predictions.jsonl",
"sha256":"..."}},"groups":{"group":["tag"]}}. Groups and --manifest are optional.
Only aggregate counts, scores, checksums and display tags enter the report.

Published input pins and cohort rules: research_round_20260925_global/results/
HRSID_OFFICIAL_PNG_TEST_INPUT_{ACTUAL,READBACK}_SAFE_20261121.json and
HRSID_OFFICIAL_PNG_TEST_SCORE_COHORTS_SAFE_20261121.json. This is a separate
historical evaluation, not a replay of the old model-specific admission.
"""
import argparse
from contextlib import redirect_stdout
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rfdetr_geofield_20261221/real"))
import metrics as m
import numpy as np
from pycocotools import mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


ARCHIVE = "f089fe3417a6c58f3e71f4bc35f8895ac6b136f29c58191b4a90442ab630d159"
MANIFEST = "dd42cbf5ef415dc152bab9160c5eb385ea33255d697fba2dddf49917eda3ee1b"
GT = "eb611754afc74c34222fa52cc04a500d1b84f956782fcbcc0e91d9766c4ac937"
COHORT = "1afb4b95632d3c301320eb07711bb48aa468d3a154f33ad84e7b28c1af110827"
MEMBER = "annotations/test2017.json"
METRICS = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AP90", "AR100")
require = m.require


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def unique(items):
    obj = dict(items)
    require(len(items) == len(obj), "Duplicate JSON key")
    return obj


def tag(value):
    return isinstance(value, str) and value.strip() and not re.search(r"[/\\:\r\n]", value)


def locked(directory):
    """Check the complete set of predictions before opening the image archive."""
    raw = (directory / "lock.json").read_bytes()
    spec = json.loads(raw, object_pairs_hook=unique)
    arms, groups = spec["arms"], spec.get("groups", {})
    require(isinstance(arms, dict) and arms and isinstance(groups, dict), "Empty or invalid lock")
    files = {}
    for name, arm in arms.items():
        require(tag(name), "Use arm tags without paths")
        rel = Path(arm["file"])
        path = (directory / rel).resolve()
        require(not rel.anchor and directory.resolve() in path.parents and path.is_file(),
                f"Invalid prediction file for {name}")
        expected = arm["sha256"].lower()
        require(re.fullmatch("[0-9a-f]{64}", expected) and digest(path) == expected,
                f"Changed prediction file for {name}")
        files[name] = (path, expected)
    for name, members in groups.items():
        require(tag(name) and isinstance(members, list) and members and
                len(set(members)) == len(members) and all(s in files for s in members),
                "Invalid group membership")
    return sha256(raw).hexdigest(), files, groups


def verify_manifest(path, sizes):
    if path is None:
        return
    raw = path.read_bytes()
    require(len(raw) == 712915 and sha256(raw).hexdigest() == MANIFEST, "Unexpected image manifest")
    rows = json.loads(raw)
    require([r["image_id"] for r in rows] == list(sizes) and
            all([r["height"], r["width"]] == sizes[r["image_id"]] for r in rows),
            "Image manifest and official roster differ")


def historical_view_digest(views):
    # Serialize the public freeze_score_cohorts.py schema solely to compare the
    # exact ordered ID lists. These historical pins never identify the new arms.
    reference = dict(
        status="HRSID_TEST_SCORING_COHORTS_FROZEN_BEFORE_PREDICTIONS",
        endpoint_sha256="011bd30ed056c871be1d61e14d71b3b2b258330a9d20cf2f164ca4a7c4f23c11",
        independent_input_readback_sha256="15aabe26b7580c55a5b5f3e4ae1558cac84294ae950f283c826de5b0720e53ee",
        image_identity_rule="Exclude decoded-RGB FIT overlaps, retain smallest original ID per remaining decoded-RGB key.",
        views=views)
    raw = json.dumps(reference, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return any(sha256(raw + ending).hexdigest() == COHORT for ending in (b"\n", b"\r\n"))


def populations(archive, manifest):
    require(archive.stat().st_size == 5698302315 and digest(archive) == ARCHIVE,
            "Expected the official PNG archive")
    with ZipFile(archive) as z:
        require(z.getinfo(MEMBER).file_size == 8608088, "Wrong TEST annotation length")
        raw = z.read(MEMBER)
        require(sha256(raw).hexdigest() == GT, "Unexpected TEST annotation bytes")
        gt = json.loads(raw)
        # CRC and size only propose duplicate groups. Never trust these alone
        # for identity: all three ID lists must match the published SHA below.
        png = {item.filename: (item.CRC, item.file_size) for item in z.infolist()
               if item.filename.lower().endswith(".png")}
    images, ann = gt["images"], gt["annotations"]
    sizes = {r["id"]: [r["height"], r["width"]] for r in images}
    require(len(sizes) == len(images) == 1962 and all(s == [800, 800] for s in sizes.values())
            and len(ann) == len({a["id"] for a in ann}) == 5922 and len(png) == 5604
            and [c["id"] for c in gt["categories"]] == [1]
            and all(a["image_id"] in sizes and a["category_id"] == 1 for a in ann)
            and len(set(sizes) - {a["image_id"] for a in ann}) == 1, "Invalid official population")
    verify_manifest(manifest, sizes)
    names = {i["id"]: "images/" + Path(i["file_name"]).stem + ".png" for i in images}
    require(len(set(names.values())) == len(sizes) and set(names.values()) <= png.keys(),
            "Missing original test PNG entries")
    outside = {png[name] for name in png.keys() - set(names.values())}
    chosen = {}
    for iid in sorted(sizes):
        key = png[names[iid]]
        if key not in outside:
            chosen.setdefault(key, iid)
    keep = set(chosen.values())
    nonempty = [a for a in ann if mask.area(mask.merge(mask.frPyObjects(a["segmentation"], 800, 800)))]
    dedup = [a for a in ann if a["image_id"] in keep]
    require((len(nonempty), len(keep), len(dedup)) == (5918, 1959, 5891),
            "Sensitivity populations differ from published counts")
    sets = dict(official=gt, empty_raster_sensitivity=dict(gt, annotations=nonempty),
                image_identity_sensitivity=dict(gt, images=[i for i in images if i["id"] in keep],
                                                annotations=dedup))
    views = {k: dict(images=[i["id"] for i in v["images"]],
                     annotations=[a["id"] for a in v["annotations"]]) for k, v in sets.items()}
    require(historical_view_digest(views), "Sensitivity populations differ from pinned ID lists")
    return sets, sizes


@lru_cache(maxsize=4096)
def validate_counts(counts):
    """Validate the compressed COCO runs before handing them to the C codec."""
    total = value = bits = n = 0
    older = prev = 0
    for c in counts:
        v = ord(c) - 48
        require(0 <= v < 64 and bits <= 25, "Malformed compressed mask")
        value |= (v & 31) << bits
        bits += 5
        if v & 32:
            continue
        if v & 16:
            value -= 1 << bits
        run = value + (older if n >= 3 else 0)
        total += run
        require(run >= 0 and total <= 640000, "Invalid RLE run")
        older, prev = prev, run
        n += 1
        bits = value = 0
    require(bits == 0 and total == 640000, "Incomplete RLE canvas")


def readback(path, expected, sizes):
    """Separate line reader retaining empty images, score ties and native gaps."""
    rows, h = {}, sha256()
    with path.open("rb") as stream:
        for line in stream:
            h.update(line)
            b = json.loads(line, object_pairs_hook=unique)
            iid, ranks, dets = b["image_id"], b["native_ranks"], b["coco"]
            require(type(iid) is int and iid in sizes and iid not in rows and
                    len(ranks) == len(dets) and ranks == sorted(set(ranks)) and
                    all(type(r) is int and 1 <= r <= 100 for r in ranks), "Bad native ranks")
            if "raw_query_count" in b:
                require(b["raw_query_count"] == 164 and b["native_count"] == 100 and
                        b["unmapped_slot1_count"] == 100 - len(dets), "Bad query accounting")
            last = 1.
            rows[iid] = []
            for d in dets:
                rle, s = d["segmentation"], d["score"]
                require(d["image_id"] == iid and d["category_id"] == 1 and
                        type(s) in (float, int) and 0 <= s <= last and
                        set(rle) == {"size", "counts"} and rle["size"] == sizes[iid] and
                        isinstance(rle["counts"], str), "Invalid native detection")
                validate_counts(rle["counts"])
                rows[iid].append(dict(image_id=iid, category_id=1, score=s, segmentation=rle))
                last = s
    require(h.hexdigest() == expected and rows.keys() == sizes.keys(), "Readback roster or SHA mismatch")
    return rows


def direct_coco(gt, rows):
    """Independent stock COCO evaluation without the project metric adapter."""
    with redirect_stdout(StringIO()):
        db = COCO()
        db.dataset = deepcopy(gt)
        db.createIndex()
        det = [dict(d) for image in gt["images"] for d in rows[image["id"]]]
        ev = COCOeval(db, db.loadRes(det), "segm")
        ev.params.imgIds = [r["id"] for r in gt["images"]]
        ev.params.catIds = [1]
        ev.params.maxDets = [1, 10, 100]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    require(abs(ev.params.iouThrs[8] - .90) < 1e-12, "Unexpected COCO IoU thresholds")
    p = ev.eval["precision"][8, :, 0, 0, -1]
    values = list(ev.stats[:6]) + [p[p >= 0].mean(), ev.stats[8]]
    return {k: 100 * float(v) for k, v in zip(METRICS, values)}


def score_arm(path, expected, sets, sizes):
    rows, actual = m.predictions(path, sizes)
    require(actual == expected and rows, "Missing or changed predictions")
    check = readback(path, expected, sizes)
    result = dict(sha256=actual, detections=len(rows), images_without_predictions=sum(
        not block for block in check.values()), original_image_order=list(check) == list(sizes))
    for key, gt in sets.items():
        keep = {i["id"] for i in gt["images"]}
        subset = {k: d for k, d in rows.items() if k[0] in keep}
        require(len(subset) == sum(len(check[i]) for i in keep), "Detection count mismatch")
        metrics, _ = m.coco_score(gt, subset)
        independent = direct_coco(gt, check)
        require(set(metrics) == set(METRICS) and all(
            v is not None and math.isfinite(v) for src in (metrics, independent)
            for v in src.values()), "Incomplete metrics")
        error = max(abs(metrics[k] - independent[k]) for k in METRICS)
        require(error <= 1.e-9, "COCO readback discrepancy")
        result[key] = dict(metrics=metrics, detections=len(subset), max_abs_difference=error)
    return result


def run(a):
    require(not a.out.exists(), "Use a new report filename")
    lock_sha, arms, groups = locked(a.predictions)
    require(lock_sha==a.lock_pin and digest(a.plan)==a.pin, "Lock identity changed")
    plan=json.loads(a.plan.read_bytes())
    lock=json.loads((a.predictions/'lock.json').read_bytes())
    expected={k:[k+'_'+s for s in ('5202','5203')] for k in plan['single']}
    require(lock['plan']==a.pin and lock['split']=='test' and groups==expected and
            set(arms)=={'fusion'}|{name for group in expected.values() for name in group},
            "Mismatch with the predeclared model roster")
    require(digest(Path(__file__))==plan['programs']['official_score.py'], "Wrong scoring source")
    print("Verified prediction hashes", len(arms), flush=True)
    sets, sizes = populations(a.archive, a.manifest)
    report = dict(split="HRSID official PNG TEST", historical_test_selection_exposure=True,
                  selection_sha256=a.pin,
                  images=1962, annotations=5922, gt_sha256=GT, archive_sha256=ARCHIVE,
                  manifest_sha256=MANIFEST if a.manifest else None, lock_sha256=lock_sha,
                  exact_cohort_sha256=COHORT, scoring_source_sha256=digest(Path(__file__)),
                  python=platform.python_version(), numpy=np.__version__,
                  pycocotools=version("pycocotools"), units="percent", max_dets=[1, 10, 100],
                  method="COCO segm. Separate native reader and direct stock COCO cross-check. "
                         "Groups are unweighted arm means, not fused detections.",
                  views={k: dict(images=len(gt["images"]), annotations=len(gt["annotations"]))
                         for k, gt in sets.items()}, arms={}, groups={})
    for name, (path, expected) in arms.items():
        report["arms"][name] = score_arm(path, expected, sets, sizes)
        print(name, report["arms"][name]["official"]["metrics"], flush=True)
    for name, members in groups.items():
        result = dict(members=members, count=len(members))
        for view in sets:
            result[view] = {k: math.fsum(report["arms"][s][view]["metrics"][k]
                                         for s in members) / len(members) for k in METRICS}
        report["groups"][name] = result
    require(digest(a.predictions / "lock.json") == lock_sha and
            all(digest(path) == expected for path, expected in arms.values()),
            "Locked predictions changed during evaluation")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--pin',required=True)
    parser.add_argument('--lock-pin',required=True)
    for key in ("archive", "manifest", "predictions", "out"):
        parser.add_argument("--" + key, type=Path, required=key != "manifest")
    run(parser.parse_args())
