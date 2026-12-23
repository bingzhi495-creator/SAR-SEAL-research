"""Compare scene overlap at equal training size. Only verified train metadata enter sampling."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json

import cv2
import numpy as np
from pycocotools import mask


HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"sar_domain_train_20261223"
OLD_HASH = "8ec423a5f5454d054767b2b316ab4d0ed14a373aa1a049ba2590deea72eb21e3"
SCENE_HASH = "586babb4a2901c71557d81398d6a69b8e85402ef21fffc6906e0f412bb21dc8c"
SENSORS = ("GF-3", "TerraSAR-X")
LIMITS = (512, 1024, 2048, 4096)
PREFIX = "rsdd-equal-20261223/"
SUBSETS = ("train", "val", "test")


def pinned(path, expected):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == expected, path.name
    return json.loads(raw)


def source(root, split, ref):
    pins = ref[split]
    db = pinned(root/(split+".json"), pins["sha256"])
    assert db["images"] == pinned(root/(split+"_images.json"), pins["roster"])
    assert len(db["images"]) == pins["images"] and len(db["annotations"]) == pins["instances"]
    return db


def output(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    assert path.read_bytes() == raw, path.name
    return sha256(raw).hexdigest()


def dump(path, obj):
    return output(path, json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2).encode("utf8"))


def subset(db, ids):
    rows = [r for r in db["images"] if r["id"] in ids]
    assert len(rows) == len(ids)
    return dict(db, images=rows, annotations=[t for t in db["annotations"] if t["image_id"] in ids])


def annotations(db):
    by_id = defaultdict(list)
    for t in db["annotations"]:
        assert t["area"] > 0 and t["category_id"] == 1 and not t["iscrowd"] and t["id"] > 0
        by_id[t["image_id"]].append(t)
    assert len(by_id) == len(db["images"]) and set(by_id) == {r["id"] for r in db["images"]}
    assert len(db["annotations"]) == len({t["id"] for t in db["annotations"]})
    return by_id


def strata(db):
    anns = annotations(db)
    grouped = defaultdict(list)
    for r in db["images"]:
        instances = anns[r["id"]]
        total = sum(t["area"] for t in instances)
        group = (r["sensor"], len(instances), bisect_right(LIMITS, total))
        grouped[group].append(r)
    return grouped


def ranking(row):
    name = row["file_name"]
    return sha256((PREFIX+name).encode("utf8")).digest(), name


def select(pool, reference):
    # Score every candidate once. Fixed ranks are unaffected by scene identity or test metadata.
    target_ids = {r["id"] for r in reference["images"]}
    assert subset(pool, target_ids) == reference
    available, target = strata(pool), strata(reference)
    selected, audit = set(), []
    for key in sorted(available):
        candidates = sorted(available[key], key=ranking)
        n = len(target.get(key, []))
        assert n <= len(candidates)
        selected.update(r["id"] for r in candidates[:n])
        audit.append(dict(sensor=key[0], ship_count=key[1], area_bin=key[2],
                          pool=len(candidates), target=n, included=len(candidates[:n])))
    matched = subset(pool, selected)
    check = strata(matched)
    assert {k: len(v) for k,v in target.items()} == {k: len(v) for k,v in check.items()}
    assert len(selected) == 2121 and len(target) == 29
    return matched, audit


def names(db):
    return {r["file_name"] for r in db["images"]}


def groups(db):
    return {r["acquisition_group"] for r in db["images"]}


def products(db):
    return {int(r["file_name"].split("_")[0]) for r in db["images"]}


def profile(db):
    anns = annotations(db)
    index = {r["id"]: r["sensor"] for r in db["images"]}
    counts, areas = Counter(), Counter()
    for i,values in anns.items():
        counts[index[i]] += len(values)
        areas[index[i]] += sum(t["area"] for t in values)
    return dict(images=len(index), instances=sum(counts.values()), acquisition_groups=len(groups(db)),
                products=len(products(db)), sensor_images=Counter(index.values()),
                sensor_instances=counts, sensor_instance_area_sum=areas,
                sensor_groups={s:len({r["acquisition_group"] for r in db["images"] if r["sensor"] == s})
                               for s in SENSORS})


def verify_images(src, dbs, ref):
    # Hash every source image in pinned order, including unused ones, before any copies.
    jpegs, pixels, products_seen = {}, set(), {}
    for k in SUBSETS:
        chain = sha256()
        for r in dbs[k]["images"]:
            name = r["file_name"]
            assert name == Path(name).name and name not in jpegs
            code = int(name.split("_")[0])
            pair = (r["sensor"],r["acquisition_group"])
            assert products_seen.setdefault(code,pair) == pair
            raw = (src/"images"/name).read_bytes()
            jpegs[name] = sha256(raw).digest()
            chain.update(jpegs[name])
            im = cv2.imdecode(np.frombuffer(raw,dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            assert im.shape == (r["height"],r["width"]) == (512,512)
            pixels.add(sha256(im.tobytes()).digest())
        assert chain.hexdigest() == ref[k]["jpg"]
    assert len(jpegs) == len(set(jpegs.values())) == len(pixels) == 3550
    assert len(products_seen) == 185
    return jpegs


def prepare(a):
    assert __debug__, "Run without -O"
    cv2.setNumThreads(1)
    prev = pinned(PREV/"results/split_rsdd.json", OLD_HASH)["splits"]
    scen = pinned(HERE/"results/split_scene.json", SCENE_HASH)["splits"]
    pool = source(a.src, "train", prev)
    reference = source(a.scene, "train", scen)
    train, strata_log = select(pool, reference)
    print("Sample fixed", profile(train), flush=True)

    # Only after fixing the selection, retrieve the original validation and test annotations.
    val = source(a.src, "val", prev)
    assert val == source(a.scene, "val", scen)
    original = source(a.src, "test", prev)
    held = source(a.scene, "test", scen)
    common = {r["id"] for r in held["images"] if r["id"] < 740}
    assert common == {r["id"] for r in held["images"]} & {r["id"] for r in original["images"]}
    test = subset(original, common)
    assert test == subset(held, common)
    assert len(common) == 166 and len(test["annotations"]) == 193
    assert groups(train) == groups(pool) and len(groups(train)) == 112
    assert groups(test) == groups(held) <= groups(train) and len(groups(test)) == 25
    assert groups(reference).isdisjoint(groups(test))
    assert groups(val).isdisjoint(groups(train) | groups(test)) and len(groups(val)) == 13
    assert groups(reference) | groups(test) == groups(train)
    assert names(train) <= names(pool)
    assert names(train).isdisjoint(names(original) | names(val))
    assert names(test).isdisjoint(names(val))
    overlap_ids = {r["id"] for r in train["images"] if r["acquisition_group"] in groups(test)}
    overlap_part = subset(train, overlap_ids)
    common_train = names(train) & names(reference)
    assert names(overlap_part) == names(train)-common_train
    assert len(overlap_ids) == 477 and len(common_train) == 1644
    assert len(names(reference)-names(train)) == len(overlap_ids)
    assert names(overlap_part) <= names(held)-names(test)
    assert names(train).isdisjoint(names(test))
    old = dict(train=pool, val=val, test=original)
    new = dict(train=train, val=val, test=test)
    pins = {k:profile(v) for k,v in new.items()}
    control = profile(reference)
    for key in ("images","instances","sensor_images","sensor_instances"):
        assert pins["train"][key] == control[key]
    assert pins["train"]["sensor_images"] == {"GF-3":1733,"TerraSAR-X":388}
    assert pins["train"]["sensor_instances"] == {"GF-3":1885,"TerraSAR-X":475}
    for db in new.values():
        for t in db["annotations"]:
            assert mask.area(mask.merge(mask.frPyObjects(t["segmentation"],512,512))) > 0

    jpegs = verify_images(a.src, old, prev)
    folder = a.out/"images"
    expected = set().union(*(names(db) for db in new.values()))
    assert len(expected) == 2361
    assert not folder.exists() or {p.name for p in folder.iterdir()} <= expected
    for split,db in new.items():
        chain = sha256()
        for r in db["images"]:
            name = r["file_name"]
            raw = (a.src/"images"/name).read_bytes()
            assert sha256(raw).digest() == jpegs[name]
            output(folder/name, raw)
            chain.update(jpegs[name])
        pins[split]["jpg"] = chain.hexdigest()
    assert {p.name for p in folder.iterdir()} == expected
    for split,db in new.items():
        pins[split]["roster"] = dump(a.out/(split+"_images.json"),db["images"])
        pins[split]["sha256"] = dump(a.out/(split+".json"),db)
    assert all(pins["val"][k] == v for k,v in prev["val"].items())
    report = dict(name="rsdd_equal", source=sha256(Path(__file__).read_bytes()).hexdigest(),
                  pool_pin=OLD_HASH, reference_pin=SCENE_HASH, splits=pins, reference_train=control,
                  rank_prefix=PREFIX, area_bin_lower_bounds=[0,*LIMITS], matched_strata=29,
                  sampling=strata_log, group_replacements=0, source_unique_jpeg=3550, source_unique_gray=3550,
                  train_val_shared_scenes=0, val_test_shared_scenes=0, train_test_shared_scenes=25,
                  train_test_shared_products=len(products(train)&products(test)),
                  original_test_in_train_or_val=0, shared_gray_across_splits=0,
                  common_train_images=len(common_train), same_test_scene_train=profile(overlap_part),
                  paired_test_identical_coco=True,
                  note="Use only the 166 common images. This model trains on 477 images from the full scene test.")
    pin = dump(a.report,report)
    print("Verified", {k:v["images"] for k,v in pins.items()}, pin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("src","scene","out","report"):
        parser.add_argument("--"+arg, type=Path, required=True)
    prepare(parser.parse_args())

