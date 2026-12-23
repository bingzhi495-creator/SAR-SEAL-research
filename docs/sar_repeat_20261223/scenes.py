"""Construct a deterministic Instance-RSDD acquisition-disjoint split from verified inputs."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "sar_domain_train_20261223"
sys.path.insert(0, str(PREVIOUS))
from rsdd_split import acquisitions

SOURCE_PIN = "8ec423a5f5454d054767b2b316ab4d0ed14a373aa1a049ba2590deea72eb21e3"
SPLITS = ("train", "val", "test")
SENSORS = ("GF-3", "TerraSAR-X")
ORDER = "rsdd-scene-20261223/"
IMG_OFFSET = 740
ANN_OFFSET = 872


def quota(n):
    return (9*n + 20)//40


def choose(sensor, rosters):
    # The two counters hold only image counts. No labels, coordinates or predictions.
    train, test = (Counter(r["acquisition_group"] for r in rosters[s] if r["sensor"] == sensor)
                   for s in ("train", "test"))
    assert set(train) == set(test)
    groups = sorted(train, key=lambda g: sha256((ORDER + str(g)).encode()).digest())
    n, m, k = sum(train.values()), sum(test.values()), quota(len(groups))
    # For a selection of j groups, bit a + (n+1)*b means (a train, b test) is reachable.
    # Counts cannot wrap to the next row since n is the full train size for this sensor.
    stride = n + 1
    mask = (1 << (stride*(m//4 + 1))) - 1
    dp = [[1] + [0]*k]
    for g in groups:
        shift = train[g] + stride*test[g]
        prev = dp[-1]
        dp.append([1]+[prev[j] | ((prev[j-1] << shift) & mask) for j in range(1, k+1)])
    # Minimize summed squared deviations from 9/40 of each source split, with
    # integer arithmetic and a hard 20-25% interval for both sample fractions.
    targets = (((40*a-9*n)**2*m*m + (40*b-9*m)**2*n*n, a, b)
               for b in range((m+4)//5, m//4+1)
               for a in range((n+4)//5, n//4+1) if (dp[-1][k] >> (a + stride*b)) & 1)
    _, a, b = min(targets)
    pos = a + stride*b
    j = k
    chosen = set()
    # Prefer lower hash ranks by taking the minimum feasible subset bitmask.
    for idx in range(len(groups)-1, -1, -1):
        if (dp[idx][j] >> pos) & 1:
            continue
        g = groups[idx]
        pos -= train[g] + stride*test[g]
        j -= 1
        chosen.add(g)
    assert j == pos == 0 and len(chosen) == k
    assert sum(train[g] for g in chosen) == a and sum(test[g] for g in chosen) == b
    assert len(groups) <= 5*k and 4*k <= len(groups)
    return chosen, dict(groups=len(groups), test_groups=k, train_available=n, train_retained=n-a,
                        moved_train=a, original_test=m, paired_test=b, full_test=a+b,
                        excluded_test=m-b, selected_groups=sorted(chosen))


def pinned(path, expected):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == expected, path.name
    return json.loads(raw)


def freeze(src):
    previous = pinned(PREVIOUS / "results/split_rsdd.json", SOURCE_PIN)["splits"]
    rosters = {s: pinned(src/(s+"_images.json"), previous[s]["roster"]) for s in SPLITS}
    selected, design = set(), {}
    for sensor in SENSORS:
        subset, design[sensor] = choose(sensor, rosters)
        assert selected.isdisjoint(subset)
        selected.update(subset)
    assert len(selected) == 25
    return previous, rosters, selected, design


def serialize(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2).encode("utf8")


def emit(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    assert path.read_bytes() == data, path.name
    return sha256(data).hexdigest()


def centers(paper):
    # Coordinates may be rounded to whole degrees. Never use them to infer port identity.
    table = paper.read_text(encoding="utf8").split("附表 1 RSDD-SAR数据集详细信息")[-1]
    rows = [line.split() for line in table.splitlines()
            if re.fullmatch(r"\s*\d+\s+(?:GF-3|TerraSAR-X)\s+.*?\s+\d+(?:-\d+)?\s*", line)]
    assert len(rows) == 125 and len({tuple(r[1:5]) for r in rows}) == 125
    return {int(r[0]): tuple(r[2:4]) for r in rows}


def product(row):
    return int(row["file_name"].split("_")[0])


def audit_inputs(src, paper, previous, rosters):
    lookup = acquisitions(paper)
    center = centers(paper)
    seen, encoded, gray = set(), set(), set()
    jpegs = {}
    products = set()
    for split in SPLITS:
        chain = sha256()
        for r in rosters[split]:
            name = r["file_name"]
            assert Path(name).name == name and name not in seen
            seen.add(name)
            products.add(product(r))
            assert lookup[product(r)] == (r["acquisition_group"], r["sensor"])
            raw = (src/"images"/name).read_bytes()
            jpg = sha256(raw).digest()
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            assert img.shape == (r["height"], r["width"]) == (512, 512)
            px = sha256(img.tobytes()).digest()
            assert jpg not in encoded and px not in gray
            encoded.add(jpg)
            gray.add(px)
            jpegs[name] = jpg
            chain.update(jpg)
        assert chain.hexdigest() == previous[split]["jpg"]
    assert len(seen) == len(encoded) == len(gray) == 3550
    return jpegs, center, dict(total=len(seen), unique_jpeg=len(encoded), unique_gray=len(gray),
                               product_codes_in_table=len(lookup), product_codes_in_data=len(products),
                               unique_sensor_center_dates=len(center), mismatched_group_or_sensor=0)


def subset(db, chosen, inside):
    images = [r for r in db["images"] if (r["acquisition_group"] in chosen) == inside]
    ids = {r["id"] for r in images}
    anns = [t for t in db["annotations"] if t["image_id"] in ids]
    return dict(db, images=images, annotations=anns)


def partition(old, chosen):
    train = subset(old["train"], chosen, False)
    moved = subset(old["train"], chosen, True)
    paired = subset(old["test"], chosen, True)
    excluded = subset(old["test"], chosen, False)
    assert {r["id"] for r in old["test"]["images"]} == set(range(IMG_OFFSET))
    assert {t["id"] for t in old["test"]["annotations"]} == set(range(1, ANN_OFFSET+1))
    images = [dict(r, id=r["id"] + IMG_OFFSET) for r in moved["images"]]
    anns = [dict(t, id=t["id"] + ANN_OFFSET, image_id=t["image_id"] + IMG_OFFSET)
            for t in moved["annotations"]]
    test = dict(paired, images=paired["images"] + images, annotations=paired["annotations"] + anns)
    assert [r for r in test["images"] if r["id"] < IMG_OFFSET] == paired["images"]
    assert [t for t in test["annotations"] if t["image_id"] < IMG_OFFSET] == paired["annotations"]
    return {"train": train, "val": old["val"], "test": test}, paired, moved, excluded


def names(db):
    return {r["file_name"] for r in db["images"]}


def profile(db):
    rows, anns = db["images"], db["annotations"]
    index = {r["id"]: r["sensor"] for r in rows}
    assert len(index) == len(rows) == len(names(db))
    assert set(index) == {t["image_id"] for t in anns}
    assert len(anns) == len({t["id"] for t in anns})
    assert all(t["id"] > 0 and t["category_id"] == 1 and not t["iscrowd"] for t in anns)
    groups = {r["acquisition_group"]: r["sensor"] for r in rows}
    sizes = Counter("small" if t["area"] < 32**2 else "medium" if t["area"] < 96**2 else "large"
                    for t in anns)
    return dict(images=len(rows), instances=len(anns), acquisition_groups=len(groups),
                products=len({product(r) for r in rows}), sensor_images=Counter(index.values()),
                sensor_instances=Counter(index[t["image_id"]] for t in anns),
                sensor_groups=Counter(groups.values()),
                area_bins={s: sizes[s] for s in ("small", "medium", "large")})


def verify(old, new, paired, excluded, chosen, center):
    groups = {k: {r["acquisition_group"] for r in v["images"]} for k,v in new.items()}
    products = {k: {product(r) for r in v["images"]} for k,v in new.items()}
    coords = {k: {center[g] for g in gs} for k,gs in groups.items()}
    assert groups["test"] == chosen and len(groups["val"]) == 13
    assert set().union(*groups.values()) == set(center)
    assert new["val"] == old["val"]
    assert names(new["train"]) <= names(old["train"])
    assert names(old["test"]).isdisjoint(names(new["train"]) | names(new["val"]))
    assert names(old["test"]) & names(new["test"]) == names(paired)
    assert names(new["test"]) == {r["file_name"] for db in old.values() for r in db["images"]
                                  if r["acquisition_group"] in chosen}
    active = set().union(*(names(db) for db in new.values()))
    assert active.isdisjoint(names(excluded)) and len(active | names(excluded)) == 3550
    checks = {}
    for x,y in combinations(SPLITS, 2):
        assert groups[x].isdisjoint(groups[y]) and products[x].isdisjoint(products[y])
        assert names(new[x]).isdisjoint(names(new[y]))
        checks[x+"_"+y] = dict(shared_scenes=0, shared_products=0, shared_gray=0,
                               shared_printed_coordinate_pairs=len(coords[x] & coords[y]))
    return checks


def prepare(a):
    assert __debug__, "Run without -O"
    cv2.setNumThreads(1)
    previous, rosters, chosen, design = freeze(a.src)
    print("Selection locked", design, flush=True)
    jpegs, center, audit = audit_inputs(a.src, a.paper, previous, rosters)
    old = {s: pinned(a.src/(s+".json"), previous[s]["sha256"]) for s in SPLITS}
    assert all(old[s]["images"] == rosters[s] for s in SPLITS)
    new, paired, moved, excluded = partition(old, chosen)
    checks = verify(old, new, paired, excluded, chosen, center)
    pins = {s: profile(new[s]) for s in SPLITS}
    assert [pins[s]["images"] for s in SPLITS] == [2121, 74, 781]
    assert len(paired["images"]) == 166 and len(moved["images"]) == 615
    assert len(excluded["images"]) == 574
    assert sum(p["instances"] for p in pins.values()) + len(excluded["annotations"]) == 4019

    folder = a.out/"images"
    expected = set().union(*(names(db) for db in new.values()))
    assert not folder.exists() or {p.name for p in folder.iterdir()} <= expected
    for split,db in new.items():
        chain = sha256()
        for r in db["images"]:
            name = r["file_name"]
            raw = (a.src/"images"/name).read_bytes()
            assert sha256(raw).digest() == jpegs[name]
            emit(folder/name, raw)
            chain.update(jpegs[name])
        pins[split]["jpg"] = chain.hexdigest()
    assert {p.name for p in folder.iterdir()} == expected
    for split,db in new.items():
        for key,suffix,obj in (("roster", "_images.json", db["images"]), ("sha256", ".json", db)):
            raw = serialize(obj)
            if split == "val":
                assert raw == (a.src/(split+suffix)).read_bytes()
            pins[split][key] = emit(a.out/(split+suffix), raw)
    assert all(pins["val"][key] == value for key,value in previous["val"].items())
    report = dict(name="rsdd_scene", source=sha256(Path(__file__).read_bytes()).hexdigest(),
                  parent_split_pin=SOURCE_PIN, paper_pin=sha256(a.paper.read_bytes()).hexdigest(),
                  target_fraction=0.225, order_key=ORDER, selection=design, input_audit=audit,
                  splits=pins, overlaps=checks, original_test_in_train_or_validation=0,
                  original_test_paired=profile(paired), former_train_held_out=profile(moved),
                  original_test_excluded=profile(excluded),
                  test_id_rule=dict(original_test="image_id < 740, unchanged",
                                    added_to_prepared_train_image_id=IMG_OFFSET,
                                    added_to_prepared_train_annotation_id=ANN_OFFSET),
                  area_bins_pixels="small <1024, medium [1024,9216), large >=9216",
                  note="Acquisition-disjoint only. Repeated locations and nearby ports can occur.")
    emit(a.report, serialize(report))
    print("Verified", {k:v["images"] for k,v in pins.items()}, sha256(serialize(report)).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("src", "out", "paper", "report"):
        p.add_argument("--"+arg, type=Path, required=True)
    prepare(p.parse_args())


