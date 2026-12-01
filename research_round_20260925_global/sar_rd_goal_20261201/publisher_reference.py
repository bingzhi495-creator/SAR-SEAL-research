"""Blind development comparison to the released OpenSAR Insight range-compressed image model."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from ultralytics import YOLO


def render(array):
    power = np.abs(array.astype(np.complex64, copy=False)) ** 2
    lo, hi = np.percentile(power, (2, 98))
    grey = (255 * np.clip((power - lo) / (hi - lo + 1e-12), 0, 1)).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=-1)


def main(args):
    files = sorted(args.validation.glob("*-vh-*-VD_*_rescaled.npy"))
    if len(files) != 311:
        raise ValueError("Expected 311 blind validation inputs")
    model = YOLO(args.weight)
    rows = {}
    # Centre coordinates are in the native, measured slow-time/range chip.
    for start in range(0, len(files), 8):
        batch = files[start:start+8]
        inputs = [render(np.load(path, allow_pickle=False)) for path in batch]
        outputs = model.predict(inputs, imgsz=640, conf=.001, iou=.5, max_det=300,
                                device=args.device, verbose=False, rect=False)
        for path, result in zip(batch, outputs):
            idx = re.search(r"VD_(\d+)_rescaled", path.name)[1]
            if result.keypoints is None:
                raise ValueError("Expected the publisher's pose head")
            # Some runtimes mask keypoint xy at visibility <0.5. Use the box
            # centre for these detections, and count fallbacks in the record.
            xy = result.keypoints.data.cpu().numpy()[:, 0]
            boxes = result.boxes.xywh.cpu().numpy()
            scores = result.boxes.conf.cpu().tolist()
            fallback = np.all(xy[:, :2] == 0, axis=1)
            points = np.where(fallback[:, None], boxes[:, :2], xy[:, :2])
            rows[idx] = {"points": [[s, float(y), float(x)] for s, (x, y) in zip(scores, points)],
                         "box_fallbacks": int(fallback.sum())}
    args.out.write_text(json.dumps(rows), encoding="utf-8")
    print(len(rows), sum(len(r["points"]) for r in rows.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("validation", "weight", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--device", default="0")
    main(parser.parse_args())
