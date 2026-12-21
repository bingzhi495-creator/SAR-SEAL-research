"""Score closed native exports with COCO and baseline-locked geometric diagnostics.

Example: python metrics.py --root INPUTS --folder WORK/5202/dev --arms base image local
    --archive HRSID.zip --out scores.json

Inputs are named directories containing STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl,
or individual jsonl files. The first arm fixes the detections for paired metrics.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
from pycocotools import mask
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import shapely

DEV = "HRSID_OFFICIAL_PNG_DEV705_AUDIT_ACTUAL_PRIVATE_20261109_01"
DEV_SHA = "393b3da233991dc5fafc98b4ddeaa341b042d9571434ef8ce53c3f2fdada5628"
STOCK = "STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl"


def require(test, msg):
    if not test:
        raise ValueError(msg)


def ground_truth(root, split):
    if split == "rsdd":
        if __package__:
            from . import rsdd
        else:
            import rsdd
        gt = rsdd.ground_truth(root)
        groups = rsdd.groups(root)
    else:
        raw = (root/DEV/"DEV_ORIGINAL_GT_PRIVATE.json").read_bytes()
        require(sha256(raw).hexdigest() == DEV_SHA, "Unexpected DEV705 GT")
        gt = json.loads(raw)
        groups = {r["id"]: r["file_name"].split("_")[0] for r in gt["images"]}
        require((len(groups), len(gt["annotations"])) == (705, 1782), "Wrong split")
    group_keys = {g: i for i, g in enumerate(sorted(set(groups.values())))}
    return gt, {iid: group_keys[g] for iid, g in groups.items()}


def predictions(path, images):
    if path.is_dir():
        path = path/STOCK
    data = path.read_bytes()
    seen, by_rank = set(), {}
    for line in data.splitlines():
        item = json.loads(line)
        iid, ranks, dets = item["image_id"], item["native_ranks"], item["coco"]
        require(iid not in seen and iid in images, "Duplicate or unknown image")
        seen.add(iid)
        require(len(dets) == len(ranks) and ranks == sorted(set(ranks)) and
                all(1 <= r <= 100 for r in ranks), "Invalid native ranks")
        prev = 1.
        for rank, det in zip(ranks, dets):
            require(det["image_id"] == iid and det["category_id"] == 1 and
                    0 <= det["score"] <= prev and det["segmentation"]["size"] == images[iid],
                    "Invalid native candidate")
            prev = det["score"]
            by_rank[iid, rank] = {k: det[k] for k in ("image_id", "category_id", "score", "segmentation")}
    require(seen == images.keys(), "Missing images")
    return by_rank, sha256(data).hexdigest()


def coco_score(gt, by_rank):
    """Return percentage points and original COCO .50 detection-to-GT identities."""
    coco = COCO()
    coco.dataset = deepcopy(gt)
    keys = list(by_rank)
    with redirect_stdout(StringIO()):
        coco.createIndex()
        dt = coco.loadRes([dict(by_rank[k]) for k in keys])
        ev = COCOeval(coco, dt, "segm")
        ev.params.catIds = [1]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    require(ev.params.maxDets == [1, 10, 100], "Unexpected detection cap")
    names = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
    values = dict(zip(names, ev.stats[:6]), AR100=ev.stats[8])
    p = ev.eval["precision"][np.isclose(ev.params.iouThrs, .90), :, 0, 0, -1]
    values["AP90"] = float(p[p >= 0].mean())
    scores = {k: 100 * float(v) if v >= 0 else None for k, v in values.items()}
    matches = {}
    for row in ev.evalImgs:
        if row is None or row["aRng"] != ev.params.areaRng[0]:
            continue
        for dt_id, aid, ignore in zip(row["dtIds"], row["dtMatches"][0], row["dtIgnore"][0]):
            if aid and not ignore:
                matches[keys[dt_id-1]] = int(aid)
    require(len(set(matches.values())) == len(matches), "Nonunique GT match")
    return scores, matches


def load_polygons(gt):
    """Reject invalid rings for continuous analysis only. Leave COCO input intact."""
    sizes = {r["id"]: (r["height"], r["width"]) for r in gt["images"]}
    rasters, shapes = {}, {}
    for ann in gt["annotations"]:
        aid = ann["id"]
        h, w = sizes[ann["image_id"]]
        seg = ann["segmentation"]
        rasters[aid] = mask.merge(mask.frPyObjects(seg, h, w))
        if not mask.area(rasters[aid]) or ann.get("iscrowd") or ann.get("ignore"):
            continue
        parts = [np.array(ring, float).reshape(-1, 2) for ring in seg]
        if any(len(p) < 3 or not np.isfinite(p).all() for p in parts):
            continue
        polygons = [shapely.Polygon(p) for p in parts]
        if not all(p.is_valid and p.area > 0 for p in polygons):
            continue
        shape = shapely.union_all(polygons).intersection(shapely.box(0, 0, w, h))
        if shape.is_valid and shape.area > 0:
            shapes[aid] = shape
    return rasters, shapes


def high_clutter(root, archive, gt, rasters):
    """Exploratory DEV-only background heterogeneity, not a land/shore label."""
    manifest = json.loads((root/DEV/"DEV_IMAGE_ONLY_MANIFEST_PRIVATE.json").read_bytes())
    per_image = defaultdict(list)
    for a in gt["annotations"]:
        per_image[a["image_id"]].append(rasters[a["id"]])
    sd = {}
    with ZipFile(archive) as z:
        for item in manifest:
            iid = item["image_id"]
            data = z.read(item["member"])
            require(sha256(data).hexdigest() == item["encoded_sha256"], "Image mismatch")
            gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            hulls = per_image[iid]
            bg = 1 - mask.decode(mask.merge(hulls)) if hulls else np.ones_like(gray)
            # Compare 32x32 blocks, discarding blocks with < 50% background.
            count = cv2.resize(bg.astype(np.float32), (25, 25), interpolation=cv2.INTER_AREA)
            means = cv2.resize((gray * bg).astype(np.float32), (25, 25), interpolation=cv2.INTER_AREA)
            sd[iid] = float(np.std(means[count >= .5] / count[count >= .5]))
    require(set(sd) == {r["id"] for r in gt["images"]}, "Mismatch in image roster")
    cut = float(np.percentile(list(sd.values()), 75))
    return {i for i, value in sd.items() if value >= cut}, cut


def strata(gt, shapes, clutter):
    """Disjoint short-axis bins and two overlapping scene diagnostics."""
    objects = defaultdict(list)
    tags = {}
    for a in gt["annotations"]:
        objects[a["image_id"]].append(a)
    for iid, anns in objects.items():
        xywh = np.array([a["bbox"] for a in anns])
        centers = xywh[:, :2] + .5 * xywh[:, 2:]
        dd = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
        np.fill_diagonal(dd, np.inf)
        for j, a in enumerate(anns):
            aid = a["id"]
            group = tags[aid] = ["all"]
            if aid in shapes:
                corners = np.array(shapes[aid].minimum_rotated_rectangle.exterior.coords)
                short = np.linalg.norm(np.diff(corners, axis=0), axis=1).min()
                group.append("short_lt8" if short < 8 - 1e-8 else
                             "short_8_to_lt16" if short < 16 - 1e-8 else "short_ge16")
            if dd[j].min() <= np.linalg.norm(xywh[j, 2:]):
                group.append("dense")
            if iid in clutter:
                group.append("high_background_variation")
    return tags


def runs(rle):
    """COCO compressed counts to disjoint pixel-edge boxes, column-major."""
    h, w = rle["size"]
    lengths, boxes = [], []
    shift = count = start = 0
    for char in rle["counts"]:
        code = ord(char) - 48
        count |= (code & 31) << shift
        shift += 5
        if code & 32:
            continue
        if code & 16:
            count -= 1 << shift
        if len(lengths) > 2:
            count += lengths[-2]
        require(count >= 0, "Negative RLE run")
        if len(lengths) % 2 and count:
            x, y = divmod(start, h)
            u, v = divmod(start + count - 1, h)
            if u == x:
                boxes.append((x, y, x+1, v+1))
            else:
                boxes.extend([(x, y, x+1, h), (u, 0, u+1, v+1)])
                if u > x+1:
                    boxes.append((x+1, 0, u, h))
        lengths.append(count)
        start += count
        shift = count = 0
    require(start == h*w and not shift, "Malformed RLE")
    return boxes


def continuous(rle, polygon):
    boxes = runs(rle)
    if not boxes:
        return 0.
    cells = shapely.box(*np.asarray(boxes).T)
    area = float(mask.area(rle))
    require(shapely.area(cells).sum() == area, "Incorrect run decomposition")
    intersection = float(shapely.area(shapely.intersection(cells, polygon)).sum())
    require(0 <= intersection <= min(polygon.area, area) + 1e-7, "Invalid intersection")
    return 100 * intersection / (area + polygon.area - intersection)


def topology(rle):
    boxes = runs(rle)
    if not boxes:
        return (0, 0)
    x0 = min(b[0] for b in boxes) - 1
    y0 = min(b[1] for b in boxes) - 1
    tile = np.zeros((max(b[3] for b in boxes) - y0 + 1, max(b[2] for b in boxes) - x0 + 1), np.uint8)
    for x, y, u, v in boxes:
        tile[y-y0:v-y0, x-x0:u-x0] = 1
    require(cv2.countNonZero(tile) == mask.area(rle), "Bad crop")
    return (cv2.connectedComponents(tile, connectivity=8)[0] - 1,
            cv2.connectedComponents(1-tile, connectivity=4)[0] - 2)


def edits(reference, arm, cache):
    out = dict(candidates=len(reference), changed=0, added_pixels=0, removed_pixels=0,
               changed_area=0, changed_topology=0, more_components=0,
               fewer_components=0, more_holes=0, fewer_holes=0)
    for key in reference:
        left, right = reference[key]["segmentation"], arm[key]["segmentation"]
        if left == right:
            continue
        p, q = int(mask.area(left)), int(mask.area(right))
        both = int(mask.area(mask.merge([left, right], intersect=True)))
        if p == q == both:
            continue
        out["changed"] += 1
        out["added_pixels"] += q - both
        out["removed_pixels"] += p - both
        out["changed_area"] += p != q
        if key not in cache:
            cache[key] = topology(left)
        a, b = cache[key], topology(right)
        out["changed_topology"] += a != b
        for j, count in enumerate(("components", "holes")):
            out["more_"+count] += b[j] > a[j]
            out["fewer_"+count] += b[j] < a[j]
    return out


def diagnostic(arm, matches, fixed, shapes, rasters, tags, groups, base_eligible):
    values, by_tag = {}, defaultdict(Counter)
    found = set(matches.values())
    for aid, names in tags.items():
        for name in names:
            by_tag[name].update(gt=1, missed_50=int(aid not in found))
    for key, aid in fixed.items():
        dt = arm[key]["segmentation"]
        gt = rasters[aid]
        both = int(mask.area(mask.merge([gt, dt], intersect=True)))
        fp, fn = int(mask.area(dt)) - both, int(mask.area(gt)) - both
        if aid in shapes:
            values[key] = continuous(dt, shapes[aid])
        for name in tags[aid]:
            by_tag[name].update(fixed_pairs=1, fp_pixels=fp, fn_pixels=fn, gt_pixels=both + fn)
    valid = defaultdict(list)
    for key in sorted(values):
        for name in tags[fixed[key]]:
            valid[name].append(key)
        if key in base_eligible:
            valid["eligible"].append(key)
    valid["all_valid"] = valid.pop("all")
    group_scores, counts = {}, {}
    for name, keys in valid.items():
        grouped = defaultdict(list)
        for key in keys:
            grouped[groups[key[0]]].append(values[key])
        group_scores[name] = {g: float(np.mean(v)) for g, v in grouped.items()}
        counts[name] = {g: len(v) for g, v in grouped.items()}
        row = by_tag[name]
        row["continuous_pairs"] = len(keys)
        row["continuous_iou"] = float(np.mean([values[k] for k in keys])) if keys else None
        row["groups"] = len(grouped)
        row["group_equal_iou"] = float(np.mean(list(group_scores[name].values()))) if grouped else None
        row["strict_gt90"] = sum(values[k] > 90. for k in keys)
    for field in ("continuous_pairs", "continuous_iou"):
        by_tag["all"][field] = by_tag["all_valid"][field]
    return dict(by_tag), group_scores, counts


def paired(reference, current):
    result = {}
    for name in reference:
        ref, cur = reference[name], current[name]
        require(ref.keys() == cur.keys(), "Different source groups")
        if not ref:
            continue
        diff = np.array([cur[g] - ref[g] for g in sorted(ref)])
        draws = np.random.default_rng(5217).choice(diff, (4096, len(diff))).mean(axis=1)
        result[name] = dict(delta=float(diff.mean()), bootstrap95=np.percentile(draws, [2.5, 97.5]).tolist())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--archive", type=Path)
    p.add_argument("--split", choices=["dev", "rsdd"], default="dev")
    p.add_argument("--folder", type=Path, default=Path("."))
    p.add_argument("--arms", nargs="+", required=True, help="name or name=path, baseline first")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    gt, groups = ground_truth(args.root, args.split)
    images = {r["id"]: [r["height"], r["width"]] for r in gt["images"]}
    rasters, shapes = load_polygons(gt)
    clutter, cut = set(), None
    if args.split == "dev" and args.archive:
        clutter, cut = high_clutter(args.root, args.archive, gt, rasters)
    tags = strata(gt, shapes, clutter)
    report = dict(split=args.split, images=len(images), gt=len(tags), valid_polygons=len(shapes),
                  pycocotools=version("pycocotools"), shapely=shapely.__version__,
                  units="AP, AR and IoU in percentage points", maxDets=[1, 10, 100],
                  background_sd_q75=cut, high_background_images=len(clutter),
                  notes=["COCO uses all labels and rematches per arm and threshold.",
                         "Continuous IoU and pixel FP/FN lock original .50 COCO matches.",
                         "Eligible further restricts to baseline mask area [32,1024).",
                         "Groups are HRSID prefixes or RSDD parents, resampled 4096 times with seed 5217.",
                         "Short axis from minimum-area oriented GT rectangle in native px.",
                         "Dense if nearest GT bbox center is within own bbox diagonal.",
                         "High background variation uses top quartile of 32px block-mean SD, excluding ship pixels. No shore labels.",
                         "Topology is 8-connected foreground and 4-connected background across all mapped predictions."],
                  arms={})
    topo_cache = {}
    for i, spec in enumerate(args.arms):
        start = perf_counter()
        name, _, path = spec.partition("=")
        require(name not in report["arms"] and name, "Duplicate or empty arm")
        arm, digest = predictions(args.folder/(path or name), images)
        if i:
            require(arm.keys() == reference.keys() and
                    all(arm[k]["score"] == reference[k]["score"] for k in arm),
                    "Ranks or confidences changed, invalid fixed-candidate contrast")
        scores, matches = coco_score(gt, arm)
        if not i:
            reference, fixed = arm, matches
            report["reference"] = name
            eligible = {k for k in fixed if 32 <= int(mask.area(arm[k]["segmentation"])) < 1024}
        detail, grouped, counts = diagnostic(arm, matches, fixed, shapes, rasters, tags, groups, eligible)
        if not i:
            reference_groups = grouped
            report["fixed_pairs_by_group"] = counts
        require(counts == report["fixed_pairs_by_group"], "Changed fixed support")
        entry = dict(predictions_sha256=digest, candidates=len(arm), matches_50=len(matches),
                     coco=scores, by_stratum=detail, delta_group_iou=paired(reference_groups, grouped),
                     continuous_iou_by_group=grouped,
                     edits_vs_reference=edits(reference, arm, topo_cache))
        report["arms"][name] = entry
        print(name, scores, detail["eligible"], f"{perf_counter()-start:.2f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
