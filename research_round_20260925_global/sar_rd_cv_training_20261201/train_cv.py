"""Small labeled SAR box-training pilot for TorchVision CV detectors."""

import argparse
import contextlib
import hashlib
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    RetinaNet_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
    retinanet_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import pil_to_tensor

from cv_metrics import match_predictions, operating_point, summarize


def read_archive(root):
    """Use LabelMe polygons and assign archive IDs before any model execution."""
    splits = {"train": [], "val": [], "test": []}
    images = sorted(root.glob("*.jpg"))
    if len(images) != 1160 or len(list(root.glob("*.json"))) != 1160:
        raise ValueError("Expected the 1,160-image SSDD LabelMe copy.")
    by_digest = {}
    for image in images:
        number = int(image.stem)
        split = "test" if number % 10 in (1, 9) else "val" if number % 10 == 0 else "train"
        annotation = json.loads(image.with_suffix(".json").read_text(encoding="utf-8-sig"))
        width, height = annotation["imageWidth"], annotation["imageHeight"]
        if Path(annotation["imagePath"]).name != image.name:
            raise ValueError("Image and label name disagree: " + image.name)
        raw = image.read_bytes()
        with Image.open(io.BytesIO(raw)) as decoded:
            if decoded.size != (width, height):
                raise ValueError("Image and label size disagree: " + image.name)
            # Compare decoded source pixels so re-encoded but identical images do not leak.
            digest = (decoded.size, hashlib.sha256(decoded.convert("RGB").tobytes()).hexdigest())
        boxes = []
        for ship in annotation["shapes"]:
            points = np.asarray(ship["points"], dtype=np.float64)
            if not ship["label"].lower().startswith("ship") or len(points) < 3 or not np.isfinite(points).all():
                raise ValueError("Unexpected polygon in " + image.name)
            lo = np.clip(points.min(axis=0), 0, [width, height])
            hi = np.clip(points.max(axis=0), 0, [width, height])
            if (hi <= lo).any():
                raise ValueError("Degenerate polygon box in " + image.name)
            boxes.append([*lo.tolist(), *hi.tolist()])
        row = (number, image, width, height, boxes)
        by_digest.setdefault(digest, []).append((split, row))
    removed = {split: 0 for split in splits}
    for group in by_digest.values():
        if len(group) == 1:
            split, row = group[0]
            splits[split].append(row)
        else:
            for split, _ in group:
                removed[split] += 1
    return splits, removed


class ShipImages:
    def __init__(self, records, label, augment=False):
        self.records = records
        self.label = label
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image_id, path, width, _, boxes = self.records[index]
        with Image.open(path) as image:
            image = pil_to_tensor(image.convert("RGB")).float().div_(255)
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.augment and torch.rand(()).item() < 0.5:
            image = image.flip(-1)
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        return image, {
            "boxes": boxes,
            "labels": torch.full((len(boxes),), self.label, dtype=torch.long),
            "image_id": torch.tensor(image_id),
        }


def collate(batch):
    return tuple(zip(*batch))


def build_model(args):
    # The two public COCO checkpoints both define a boat class; transfer its head.
    if args.model == "faster":
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        model = maskrcnn_resnet50_fpn(
            weights=weights, trainable_backbone_layers=3,
            min_size=args.min_size, max_size=args.max_size, box_score_thresh=0.005,
        )
        model.roi_heads.mask_roi_pool = None
        model.roi_heads.mask_head = None
        model.roi_heads.mask_predictor = None
        old = model.roi_heads.box_predictor
        head = FastRCNNPredictor(old.cls_score.in_features, 2)
        boat = weights.meta["categories"].index("boat")
        with torch.no_grad():
            head.cls_score.weight.copy_(old.cls_score.weight[[0, boat]])
            head.cls_score.bias.copy_(old.cls_score.bias[[0, boat]])
            indices = list(range(4)) + list(range(4 * boat, 4 * boat + 4))
            head.bbox_pred.weight.copy_(old.bbox_pred.weight[indices])
            head.bbox_pred.bias.copy_(old.bbox_pred.bias[indices])
        model.roi_heads.box_predictor = head
        return model, 1, weights.url

    weights = RetinaNet_ResNet50_FPN_Weights.DEFAULT
    model = retinanet_resnet50_fpn(
        weights=None, weights_backbone=None, min_size=args.min_size,
        max_size=args.max_size, score_thresh=0.005,
    )
    if args.retina_weights is None:
        raise ValueError("--retina-weights requires the public torchvision COCO checkpoint.")
    model.load_state_dict(torch.load(args.retina_weights, map_location="cpu", weights_only=True))
    # Match Faster R-CNN's trainable stages and keep the pretrained BN values fixed.
    for name, param in model.backbone.body.named_parameters():
        param.requires_grad_(name.split(".")[0] in {"layer2", "layer3", "layer4"})
    old = model.head.classification_head
    boat = weights.meta["categories"].index("boat")
    logits = old.cls_logits
    head = nn.Conv2d(logits.in_channels, old.num_anchors, logits.kernel_size, padding=logits.padding)
    indices = torch.arange(old.num_anchors) * old.num_classes + boat
    with torch.no_grad():
        head.weight.copy_(logits.weight[indices])
        head.bias.copy_(logits.bias[indices])
    old.cls_logits = head
    old.num_classes = 1
    return model, 0, weights.url


def freeze_backbone_bn(model):
    for module in model.backbone.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
            for param in module.parameters():
                param.requires_grad_(False)


@torch.inference_mode()
def infer(model, loader, device):
    model.eval()
    predictions = []
    for images, targets in loader:
        output = model([image.to(device) for image in images])
        for pred, target in zip(output, targets):
            image_id = target["image_id"].item()
            predictions.extend(
                (image_id, float(score), box)
                for score, box in zip(pred["scores"].tolist(), pred["boxes"].tolist())
            )
    return predictions


def evaluate(records, predictions):
    gt = {image_id: boxes for image_id, _, _, _, boxes in records}
    coco = COCO()
    coco.dataset = {"info": {}, "licenses": [], "images": [], "annotations": [],
                    "categories": [{"id": 1, "name": "ship"}]}
    annotations = coco.dataset["annotations"]
    for image_id, _, width, height, boxes in records:
        coco.dataset["images"].append({"id": image_id, "width": width, "height": height})
        for x0, y0, x1, y1 in boxes:
            annotations.append({
                "id": len(annotations) + 1, "image_id": image_id, "category_id": 1,
                "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0), "iscrowd": 0,
            })
    result = [{"image_id": image_id, "category_id": 1,
               "bbox": [x0, y0, x1 - x0, y1 - y0], "score": score}
              for image_id, score, (x0, y0, x1, y1) in predictions]
    stats = [-1] * 3
    if result:
        with contextlib.redirect_stdout(io.StringIO()):
            coco.createIndex()
            evaluator = COCOeval(coco, coco.loadRes(result), "bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        stats = evaluator.stats[:3].tolist()
    return dict(zip(("ap", "ap50", "ap75"), stats)), match_predictions(gt, predictions), len(annotations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=("faster", "retina"), required=True)
    parser.add_argument("--retina-weights", type=Path)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--min-size", type=int, default=448)
    parser.add_argument("--max-size", type=int, default=640)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    started = time.perf_counter()

    data, duplicated_images_removed = read_archive(args.dataset)
    counts = {split: {"images": len(entries), "ships": sum(len(row[-1]) for row in entries),
                      "empty_images": sum(not row[-1] for row in entries)}
              for split, entries in data.items()}
    print("Data and split", json.dumps(counts), "removed duplicates", duplicated_images_removed, flush=True)
    model, label, source = build_model(args)
    model.to(device)
    freeze_backbone_bn(model)
    rng = torch.Generator().manual_seed(args.seed)
    train = DataLoader(ShipImages(data["train"], label, augment=True), shuffle=True, generator=rng,
                       collate_fn=collate, batch_size=args.batch_size)
    val_and_test = {s: DataLoader(ShipImages(data[s], label), collate_fn=collate, batch_size=args.batch_size)
                    for s in ("val", "test")}

    init, init_matches, n_val = evaluate(data["val"], infer(model, val_and_test["val"], device))
    init["at_validation_recall_80"] = operating_point(init_matches, n_val, 0.8)
    print("COCO initialization, validation", json.dumps(init), flush=True)
    opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.004,
                          momentum=0.9, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 20) * (0.1 + 0.9 * (1 + math.cos(math.pi * i / args.steps)) / 2),
    )
    history = []
    model.train()
    freeze_backbone_bn(model)
    iterator = iter(train)
    for step in range(1, args.steps + 1):
        try:
            images, targets = next(iterator)
        except StopIteration:
            iterator = iter(train)
            images, targets = next(iterator)
        losses = model(
            [image.to(device) for image in images],
            [{k: v.to(device) for k, v in target.items()} for target in targets],
        )
        loss = sum(losses.values())
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite training loss at step " + str(step))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        opt.step()
        schedule.step()
        history.append(loss.item())
        if step == 1 or step % 40 == 0:
            print(f"step={step} mean_loss={np.mean(history[-40:]):.5f} seconds={time.perf_counter()-started:.1f}",
                  flush=True)

    path = args.output / "detector.pt"
    torch.save(model.state_dict(), path)
    final_val, val_matches, n_val = evaluate(data["val"], infer(model, val_and_test["val"], device))
    cutoff = operating_point(val_matches, n_val, 0.8)
    final_test, test_matches, n_test = evaluate(data["test"], infer(model, val_and_test["test"], device))
    result = {
        "model": args.model, "initial_weights": source, "seed": args.seed, "steps": args.steps,
        "batch_size": args.batch_size, "image_size": [args.min_size, args.max_size],
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__},
        "device": torch.cuda.get_device_name(0), "split": "numeric suffix, val=0, test=1/9",
        "split_counts": counts, "duplicate_decoded_images_removed": duplicated_images_removed,
        "validation_before": init, "validation_after": final_val, "validation_operating_point": cutoff,
        "test_after": final_test, "test_at_locked_threshold": summarize(test_matches, n_test, cutoff["threshold"]),
        "loss_first_40": float(np.mean(history[:40])), "loss_last_40": float(np.mean(history[-40:])),
        "elapsed_seconds": time.perf_counter() - started,
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
