"""Run a frozen three-class image detector and score the original blind detections as fixed boxes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.models.detection.transform import resize_boxes

from model import three_class


def load_image(path):
    values = np.abs(np.load(path, allow_pickle=False)).astype(np.float32)
    if values.shape != (512, 512) or not np.isfinite(values).all():
        raise ValueError("Invalid phase image")
    upper = max(float(np.percentile(values, 99.8)), 1.e-6)
    return torch.from_numpy(np.clip(values / upper, 0., 1.)).cuda()[None].repeat(3, 1, 1)


def run(args):
    base = json.loads(args.base.read_text())
    physics = json.loads(args.physics.read_text())
    paths = sorted(args.images.glob("*.npy"))
    if len(paths) != 311 or set(base) != set(physics) or set(base) != {p.stem for p in paths}:
        raise ValueError("All validation charts must be present")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.37)
    model, _ = three_class()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval().cuda()
    blind, gated, conditional = {}, {}, {}
    with torch.inference_mode():
        for start in range(0, len(paths), 4):
            batch = paths[start:start+4]
            inputs = [load_image(path) for path in batch]
            original_sizes = [tuple(x.shape[-2:]) for x in inputs]
            images, _ = model.transform(inputs)
            features = model.backbone(images.tensors)
            proposals, _ = model.rpn(images, features)
            hits, _ = model.roi_heads(features, proposals, images.image_sizes)
            hits = model.transform.postprocess(hits, images.image_sizes, original_sizes)
            fixed = []
            for i, path in enumerate(batch):
                k = path.stem
                if base[k]["boxes"] != physics[k]["boxes"] or len(physics[k]["scores"]) != len(base[k]["boxes"]):
                    raise ValueError("The two original detectors must share the exact boxes")
                boxes = torch.tensor(base[k]["boxes"], dtype=torch.float32, device="cuda").reshape(-1, 4)
                fixed.append(resize_boxes(boxes, original_sizes[i], images.image_sizes[i]))
            pooled = model.roi_heads.box_roi_pool(features, fixed, images.image_sizes)
            logits, _ = model.roi_heads.box_predictor(model.roi_heads.box_head(pooled))
            prob = logits[:, [1, 2]].softmax(1)[:, 0].cpu().split([len(b) for b in fixed])
            for path, hit, ship in zip(batch, hits, prob):
                k = path.stem
                blind[k] = {"boxes": hit["boxes"].cpu().tolist(), "scores": hit["scores"].cpu().tolist()}
                conditional[k] = {"boxes": base[k]["boxes"], "scores": ship.tolist()}
                gated[k] = {"boxes": base[k]["boxes"], "scores": (np.array(physics[k]["scores"]) * ship.numpy()).tolist()}
    for result, name in ((blind, "ship"), (conditional, "conditional"), (gated, "gated")):
        (args.out / (name + ".json")).write_text(json.dumps(result, separators=(",", ":")))
        print(name, sum(len(row["scores"]) for row in result.values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("images", "weights", "base", "physics", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    run(p.parse_args())
