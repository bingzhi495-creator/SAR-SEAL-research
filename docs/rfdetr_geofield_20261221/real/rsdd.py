"""Read the historical Instance-RSDD 74-chip evaluation subset.

The chips come from the author's train split, covering 13 parent scenes
outside its 740-chip test roster. Their use here is frozen transfer only.
Labels are never loaded by samples(). The detector's usual val576 transform
must receive the native RGB image and map its masks back to 512 x 512.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

from PIL import Image


INTAKE = Path("INSTANCE_RSDD_RESERVE74_INTAKE_ACTUAL_20261123_01/intake")
MANIFEST_SHA = "154d0d748b96df0d56ac249adcb8b6ae63275a09dfd7a0d7480839005e044338"
TRAIN_SHA = "54c92363aafe07dca084382a258190d436005d8df839f5de13995c89bd662b92"
TRAIN = Path(__file__).resolve().parents[3] / "Instance-RSDD/annotation_coco/train.json"


def _verified(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Instance-RSDD file identity mismatch for {path.name}")
    return data


def _manifest(root):
    path = Path(root) / INTAKE / "IMAGE_MANIFEST_PRIVATE.json"
    doc = json.loads(_verified(path, MANIFEST_SHA))
    items = doc["items"]
    ids = [r["image_id"] for r in items]
    if not (ids == doc["expected_ids"] and len(set(ids)) == len(items) == 74
            and len({r["acquisition_group"] for r in items}) == 13
            and Counter(r["sensor"] for r in items) == {"GF-3": 42, "TerraSAR-X": 32}):
        raise ValueError("Reserve74 image roster mismatch")
    return items


def image_paths(root: Path) -> dict[int, Path]:
    return {r["image_id"]: Path(root) / INTAKE / r["image_ref"]["path"] for r in _manifest(root)}


def groups(root: Path) -> dict[int, int]:
    """Use the 13 published parent scenes, independent of the filename prefix."""
    return {r["image_id"]: r["acquisition_group"] for r in _manifest(root)}


def samples(root: Path):
    """Yield manifest-order (metadata, PIL RGB image), with no annotation access."""
    for item in _manifest(root):
        ref = item["image_ref"]
        name = item["source_image_name"]
        data = _verified(Path(root) / INTAKE / ref["path"], ref["sha256"])
        with Image.open(BytesIO(data)) as im:
            rgb = im.convert("RGB")
        if not (len(data) == ref["bytes"] and ref["path"] == "images/" + name
                and list(rgb.size[::-1]) == item["original_hw"] == [512, 512]
                and sha256(rgb.tobytes()).hexdigest() == item["rgb_sha256"]):
            raise ValueError(f"Decoded RGB mismatch for {name}")
        yield dict(item, file_name=name, height=512, width=512), rgb


def ground_truth(root: Path, annotation: Path = TRAIN) -> dict:
    """Return the original COCO rows for scoring, preserving area and polygon vertices."""
    names = {r["image_id"]: r["source_image_name"] for r in _manifest(root)}
    data = _verified(Path(annotation), TRAIN_SHA)
    # This pinned author file uses flat annotation objects with polygon arrays.
    # Decode only the selected objects, as in score_reserve.select_labels.
    start = data.index(b'"annotations": [') + len(b'"annotations": [')
    end = data.index(b'], "categories"', start)
    header = json.loads(data[:start] + data[end:])
    images = [r for r in header["images"] if r["id"] in names]
    entries = re.findall(rb'\{[^{}]+\}', data[start:end])
    keep = []
    for entry in entries:
        image_id, = re.findall(rb'"image_id"\s*:\s*(\d+)', entry)
        if int(image_id) in names:
            keep.append(json.loads(entry))
    if not (len(entries) == 3147 and len(keep) == len({a["id"] for a in keep}) == 81
            and [r["id"] for r in images] == list(names)
            and all(r["width"] == r["height"] == 512 and names[r["id"]] == r["file_name"] for r in images)
            and all(a["id"] > 0 and a["category_id"] == 1 and len(a["segmentation"]) == 1 for a in keep)):
        raise ValueError("Reserve74 original annotation identity mismatch")
    return {"info": {}, **header, "images": images, "annotations": keep}
