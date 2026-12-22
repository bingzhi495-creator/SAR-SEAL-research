"""Validation-only RF-DETR inference. No training, test split, or other detectors.

Usage after det_rf.py, with the same root, names and work directories:
python -I -B -X utf8 det_rf_eval.py --root ... --names ... --work ... --out results

From Python, RFDetector(work)(gray) returns a float32 (N, 5) array of
continuous xyxy edges in the input image and ship scores, in descending order.
"""
import argparse
from pathlib import Path
import json
import sys
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from det_rf import COCO, NAMES, ShipRF, configure, digest, load_data, read, xyxy
import box_eval


MODES = ("single", "rot4", "rot4_tile4")
THRESH = .005
CAP = 100


def views(mode):
    """Each tuple is (tile x, tile y, source side, rotation in quarter turns, network side)."""
    if mode not in MODES:
        raise ValueError("Unknown view set")
    spec = [(0, 0, 800, k, 576) for k in range(1 if mode == "single" else 4)]
    if mode == "rot4_tile4":
        spec.extend((x, y, 480, 0, 528) for y in (0, 320) for x in (0, 320))
    return spec


def invert(pred, spec):
    """Undo rotation on pixel edges and exclude boxes cut by internal crop edges."""
    x, y, span, turns, _ = spec
    pred = pred[(pred[:, 4] >= THRESH)].copy()
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite detection")
    box = pred[:, :4]
    np.clip(box, 0, 1, out=box)
    for _ in range(turns):
        box[:] = np.column_stack([1-box[:, 3], box[:, 0], 1-box[:, 1], box[:, 2]])
    box *= span
    valid = (box[:, 2:] > box[:, :2]).all(1)
    if x:
        valid &= box[:, 0] > 2
    if y:
        valid &= box[:, 1] > 2
    if x+span < 800:
        valid &= box[:, 2] < span-2
    if y+span < 800:
        valid &= box[:, 3] < span-2
    box += [x, y, x, y]
    valid &= (box[:, 2:] > box[:, :2]).all(1)
    return pred[valid]


def capped(pred):
    keep = np.argsort(-pred[:, 4], kind="stable")[:CAP]
    ans = pred[keep]
    return ans[ans[:, 4].astype(np.float64) >= THRESH]


def merge(all_preds):
    """Fuse one detection per view at IoU >= .55, including repeated tile coverage."""
    if len(all_preds) == 1:
        return capped(all_preds[0])
    boxes = np.concatenate(all_preds)
    if len(boxes) == 0:
        return boxes
    ids = np.repeat(np.arange(len(all_preds)), [len(p) for p in all_preds])
    order = np.argsort(-boxes[:, 4], kind="stable")
    areas = np.prod(boxes[:, 2:4] - boxes[:, :2], axis=1)
    outputs = []
    while len(order):
        i = order[0]
        b = boxes[order]
        overlap = (np.minimum(b[:, 2:4], boxes[i, 2:4]) - np.maximum(b[:, :2], boxes[i, :2])).clip(min=0)
        inter = np.prod(overlap, axis=1)
        matched = inter >= .55*(areas[i]+areas[order]-inter)
        group = order[matched]
        order = order[~matched]
        # An extra proposal from the same view contributes no extra confidence.
        chosen, first = np.unique(ids[group], return_index=True)
        votes = boxes[group[first]]
        weights = votes[:, 4].astype(np.float64)**2
        center = np.average(votes[:, :4], weights=weights, axis=0)
        # Four whole-image votes. All overlapping crops collectively supply at
        # most one additional vote so the image center has no confidence bonus.
        wide = votes[chosen < 4, 4].sum()
        crops = votes[chosen >= 4, 4]
        avg = (wide + (crops.max() if len(crops) else 0)) / (4 + int(len(all_preds) > 4))
        score = .55 * boxes[i, 4] + .45 * avg
        outputs.append([*center, min(1., score)])
    return capped(np.asarray(outputs, dtype=np.float32))


class RFDetector:
    def __init__(self, work, mode=None, device="cuda"):
        work = Path(work)
        train = read(work / "training.json")
        if mode is None:
            choice = read(work / "selection.json")
            assert choice["ema_sha256"] == train["ema_sha256"]
            mode = choice["mode"]
        self.spec = views(mode)
        self.device = torch.device(device)
        path = work / "ema.pt"
        if digest(path) != train["ema_sha256"] or train["weights_sha256"] != COCO:
            raise ValueError("Unexpected RF checkpoint or initialization")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["steps"] == train["steps"] and ck["groups"] == train["group_detr"]
        self.net = ShipRF(ck["groups"])
        self.net.load_state_dict(ck["model"], strict=True)
        self.net.eval().requires_grad_(False).to(device)

    @torch.inference_mode()
    def predict_views(self, gray):
        if gray.dtype != np.uint8 or gray.shape != (800, 800):
            raise ValueError("Expected HRSID uint8 gray, shape (800,800)")
        detections = []
        # Keep exactly the same batch shapes when replaying any subset.
        for batch in (self.spec[:1], self.spec[1:4], self.spec[4:]):
            if not batch:
                continue
            inputs = []
            for x, y, size, turns, side in batch:
                crop = np.rot90(gray[y:y+size, x:x+size], turns)
                inputs.append(cv2.resize(crop, (side, side), interpolation=cv2.INTER_LINEAR))
            image = torch.from_numpy(np.stack(inputs)).to(self.device)[:, None].float() / 255
            raw = self.net(image)
            pred = torch.cat([xyxy(raw["pred_boxes"]), raw["pred_logits"][:, :, :1].sigmoid()], 2)
            pred = pred.cpu().numpy()
            if not np.isfinite(pred).all():
                raise ValueError("Non-finite RF output")
            detections.extend(invert(p, spec) for p, spec in zip(pred, batch, strict=True))
        return detections

    def __call__(self, gray):
        return merge(self.predict_views(gray))


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def evaluate(a):
    configure(7231)
    report = read(a.work / "training.json")
    assert report["train_split_sha256"] == NAMES["train"]
    full = RFDetector(a.work, "rot4_tile4")
    count = sum(v.numel() for v in full.net.parameters())
    trainable = sum(report["trainable"].values())
    assert count >= trainable
    ids, images, _ = load_data(a.root, a.names, "val")
    gt_file = a.root / "annotations/train2017.json"
    truth, groups = box_eval.source.ground_truth(gt_file, "val")
    assert set(groups) == set(ids)
    all_modes = {k: {} for k in MODES}
    start = time.perf_counter()
    for j, (iid, image) in enumerate(zip(ids, images, strict=True), 1):
        candidates = full.predict_views(image)
        for mode in MODES:
            all_modes[mode][iid] = merge(candidates[:len(views(mode))]).tolist()
        if j % 50 == 0:
            print("val", j, "elapsed", round(time.perf_counter()-start, 2), flush=True)
    seconds = time.perf_counter()-start
    result = {}
    for mode, records in all_modes.items():
        path = a.work / (mode + ".json")
        write(path, records)
        rows, counts = box_eval.read_boxes(path, groups)
        metrics, _ = box_eval.official(truth, rows)
        specs = views(mode)
        result[mode] = dict(metrics=metrics, views=len(specs),
                            view_format="crop x, crop y, source side, CCW quarter turns, network side",
                            inputs=specs, pixels_per_image=sum(s[-1]**2 for s in specs), **counts)
        print(mode, metrics, flush=True)
    mode = max(MODES, key=lambda k: result[k]["metrics"]["AP"])
    # Re-run the selected interface without split-level merging or labels.
    full.spec = views(mode)
    checked = np.linspace(0, len(images)-1, 12, dtype=int)
    before = time.perf_counter()
    for idx in checked:
        actual = full(images[idx])
        wanted = np.asarray(all_modes[mode][ids[idx]], dtype=np.float32).reshape(-1, 5)
        np.testing.assert_allclose(actual, wanted, atol=1e-4, rtol=0)
    replay_seconds = time.perf_counter()-before
    src = a.work / (mode + ".json")
    with (a.work / "val.json").open("xb") as f:
        f.write(src.read_bytes())
    assert digest(a.work / "val.json") == result[mode]["boxes_sha256"]
    choice = dict(mode=mode, ema_sha256=report["ema_sha256"], val_sha256=digest(src))
    write(a.work / "selection.json", choice)
    a.out.mkdir(parents=True, exist_ok=True)
    info = dict(training=report, total_parameters=count, trainable_parameters=trainable,
                model_notes=dict(pretraining="COCO RF-DETR Seg Nano, segmentation head removed",
                                 classifier_rows=[9,0], ship_slot=0,
                                 encoder="DINOv2-S 12 blocks unfrozen, patch 12 px, 1 window",
                                 cells="After block 6. Nine 4x4 subcells, log contrast, peak minus mean, horizontal and vertical differences, grouped convolution, channel shuffle, bounded zero-initialized write.",
                                 optimizer="AdamW fused, weight decay 0.0001, global gradient clip 0.2",
                                 schedule="Warm-up, flat until 58%, cosine to 10%. End step estimated at step 50 and after epochs 1 to 4 from elapsed training time.",
                                 augment="D4, random centered-on-object crops at p=0.52, gain 0.83 to 1.17 and bias -0.04 to +0.04",
                                 objective="5 L1 + 2 GIoU + 2 IoU-aware BCE. Hungarian matches separately for proposals and each of 4 decoder layers.",
                                 ema="Parameter EMA after each update, decay 0.997 * (1-exp(-steps/500))"),
                label_source="HRSID JPG train2017.json original COCO boxes, continuous xyxy edges",
                eval_split="val", images=len(ids), instances=len(truth["annotations"]),
                val_names_sha256=NAMES["val"], metric="COCO bbox AP and AR, percent", max_dets=[1,10,100],
                selection_rule="Maximum validation bbox AP among the three specified view sets. Validation-selected.",
                chosen=choice, variants=result, minimum_score=THRESH, max_per_image=CAP,
                fusion="Greedy seed IoU >= 0.55, best per view. Coordinate weights score squared. Score 55% peak plus 45% mean support, all tiles share one confidence vote.",
                selected_interface_replay=dict(images=len(checked), atol=1e-4, seconds=replay_seconds,
                                               milliseconds_per_image=1000*replay_seconds/len(checked)),
                tta_seconds_all_variants=seconds, tta_seconds_per_image=seconds/len(ids),
                seconds_scope="Shared eight-view pass plus merging all variants, excludes loading, JSON and COCO evaluation",
                inference_precision="FP32 with TF32 allowed", peak_inference_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                python=sys.version.split()[0], numpy=np.__version__, opencv=cv2.__version__,
                trainer_sha256=digest(HERE / "det_rf.py"), evaluator_sha256=digest(Path(__file__)),
                scorer_sha256=digest(Path(box_eval.__file__)))
    write(a.out / "det_rf.json", info)
    box_eval.run(argparse.Namespace(gt=gt_file, boxes=a.work / "val.json", out=a.out / "det_rf_val.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "names", "work", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    evaluate(parser.parse_args())
