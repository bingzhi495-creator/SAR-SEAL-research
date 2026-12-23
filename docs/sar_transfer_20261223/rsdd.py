"""Verify closed RSDD-SAR JPEG intakes against the Instance-RSDD author split.

Only the aggregate report is suitable for publication. The derived COCO
files, image rosters and original JPEGs stay in the private output directory.
The development set is a historical subset of the author's train split.
"""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from collections import Counter
import zlib

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask

PINS = {
    "test": ("ed5be06ac39b4cd5c373c00fdba132bc8f0ad1260023e2001c5e2d24a33f0760",
             "16a546e96d6e76d3afbfbe4f380b182505494818b35f1c8bcc960e6d4d1b2184",
             740, 872, 112, {"GF-3": 583, "TerraSAR-X": 157}),
    "dev": ("54c92363aafe07dca084382a258190d436005d8df839f5de13995c89bd662b92",
            "154d0d748b96df0d56ac249adcb8b6ae63275a09dfd7a0d7480839005e044338",
            74, 81, 13, {"GF-3": 42, "TerraSAR-X": 32}),
}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(path, pin):
    data = path.read_bytes()
    if sha(data) != pin:
        raise ValueError(f"Unexpected source fingerprint for {path.name}")
    return json.loads(data)


def put(path, blob):
    if not path.exists():
        with path.open("xb") as f:
            f.write(blob)
    if path.read_bytes() != blob:
        raise ValueError(f"Refusing to replace different content at {path.name}")
    return sha(blob)


def save(path, data):
    return put(path, json.dumps(data, ensure_ascii=False, sort_keys=True,
                               allow_nan=False, separators=(",", ":")).encode("utf8"))


def size(area):
    return "small" if area < 1024 else "medium" if area < 9216 else "large"


def prepare(a, split, seen):
    label_pin, roster_pin, count, nobj, ngroup, sensors = PINS[split]
    source = "train" if split == "dev" else "test"
    intake = a.dev if split == "dev" else a.test
    roster = read(intake / "IMAGE_MANIFEST_PRIVATE.json", roster_pin)
    db = read(a.annotations / (source + ".json"), label_pin)
    ids = [r["image_id"] for r in roster["items"]]
    assert ids == roster["expected_ids"] and len(ids) == len(set(ids)) == count
    lookup = {r["id"]: r for r in db["images"]}
    assert len(lookup) == len(db["images"])
    if split == "test":
        assert set(ids) == set(lookup)
    out = []
    groups = set()
    for r in roster["items"]:
        item = lookup[r["image_id"]]
        name = item["file_name"]
        ref = r["image_ref"]
        assert name == Path(name).name == r["source_image_name"]
        assert name.endswith(".jpg") and ref["path"] == "images/" + name
        assert item["height"] == item["width"] == 512
        blob = (intake / ref["path"]).read_bytes()
        assert len(blob) == ref["bytes"] and sha(blob) == ref["sha256"]
        assert zlib.crc32(blob) == int(r["zip_crc32"], 16)
        with Image.open(BytesIO(blob)) as image:
            assert image.format == "JPEG" and image.size == (512, 512)
            rgb = sha(image.convert("RGB").tobytes())
            assert rgb == r["rgb_sha256"]
        gray = cv2.imdecode(np.frombuffer(blob, "u1"), cv2.IMREAD_GRAYSCALE)
        assert gray.shape == (512, 512)
        tags = dict(name=name, encoded=ref["sha256"], rgb=rgb, gray=sha(gray.tobytes()))
        for field, key in tags.items():
            if key in seen[field]:
                raise ValueError(f"Duplicate {field} in or between source splits")
            seen[field].add(key)
        put(a.out / "images" / name, blob)
        groups.add(r["acquisition_group"])
        out.append(dict(item, sensor=r["sensor"], acquisition_group=r["acquisition_group"]))
    assert Counter(i["sensor"] for i in out) == sensors and len(groups) == ngroup
    ships = [c for c in db["categories"] if c["id"] == 1]
    assert len(ships) == 1 and ships[0]["name"] == "ship"
    mapped = {i["id"]: i["sensor"] for i in out}
    anns = []
    areas, pixel_areas, by_sensor = Counter(), Counter(), Counter()
    for t in db["annotations"]:
        if t["image_id"] not in mapped:
            continue
        assert t["category_id"] == 1 and not t["iscrowd"] and t["area"] > 0
        assert len(t["segmentation"]) == 1
        poly = np.asarray(t["segmentation"][0], float).reshape(-1, 2)
        assert len(poly) >= 3 and np.isfinite(poly).all() and poly.min() >= 0 and poly.max() < 512
        rle = mask.merge(mask.frPyObjects(t["segmentation"], 512, 512))
        raster = int(mask.area(rle))
        assert raster > 0
        areas[size(t["area"])] += 1
        pixel_areas[size(raster)] += 1
        by_sensor[mapped[t["image_id"]]] += 1
        # COCOeval uses zero as the unmatched annotation sentinel. Preserve
        # the original image IDs, polygon coordinates and reported areas.
        anns.append(dict(t, id=t["id"] + 1))
    assert len(anns) == nobj == len({x["id"] for x in anns})
    assert min(x["id"] for x in anns) > 0 and {x["image_id"] for x in anns} == set(ids)
    labels = dict(db, categories=ships, images=out, annotations=anns)
    digest = save(a.out / (split + ".json"), labels)
    roster_hash = save(a.out / (split + "_images.json"), out)
    return groups, dict(source_split=source, images=count, instances=nobj,
                        acquisition_groups=ngroup, images_by_sensor=sensors, instances_by_sensor=by_sensor,
                        author_area=areas, raster_area=pixel_areas, annotation_source=label_pin,
                        intake_manifest=roster_pin, sha256=digest, images_sha256=roster_hash)


def main(a):
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled")
    folder = a.out / "images"
    folder.mkdir(parents=True, exist_ok=True)
    seen = {k: set() for k in ("name", "encoded", "rgb", "gray")}
    dev_groups, dev = prepare(a, "dev", seen)
    test_groups, test = prepare(a, "test", seen)
    assert not dev_groups & test_groups
    assert {p.name for p in folder.glob("*.jpg")} == seen["name"]
    pin = hashlib.sha256()
    for name in sorted(seen["name"]):
        pin.update((name + sha((folder / name).read_bytes())).encode())
    report = dict(source=sha(Path(__file__).read_bytes()), jpg=pin.hexdigest(),
                  splits=dict(test=test, dev=dev), annotation_id_offset=1, category_ids=[1],
                  duplicate_jpegs=0, duplicate_gray=0, duplicate_rgb=0, shared_acquisition_groups=0,
                  interpretation="Official test. Development is a historical train subset. Original COCO area retained.")
    save(a.report, report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("annotations", "test", "dev", "out", "report"):
        p.add_argument("--" + key, type=Path, required=True)
    main(p.parse_args())
