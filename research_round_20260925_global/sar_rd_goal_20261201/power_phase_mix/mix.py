"""Train correct/mismatched phase-derived additions to unchanged fixed power-image detections."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import numpy as np

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "polarimetric_rerank"))
from rerank_physics import FIELDS, amplitudes, ap, extract, feature, fit, replace_scores, score, training_targets


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def shifted_donors(metadata):
    groups = defaultdict(lambda: defaultdict(list))
    for key, (scene, swath) in metadata.items():
        groups[scene][swath].append(key)
    assignment = {}
    for groups_by_swath in groups.values():
        single = []
        pools = []
        for _, keys in sorted(groups_by_swath.items()):
            if len(keys) == 1:
                single.extend(keys)
            else:
                pools.append(keys.copy())
        if len(single) == 1 and pools:
            min(pools, key=lambda g: (len(g), min(map(int, g)))).extend(single)
        elif single:
            pools.append(single)
        for keys in pools:
            keys = sorted(keys, key=int)
            offset = len(keys) // 2
            for i, key in enumerate(keys):
                assignment[key] = keys[(i + offset) % len(keys)]
    if set(assignment) != set(metadata) or set(assignment.values()) != set(metadata):
        raise ValueError("Control assignment must be a permutation")
    if any(k == d or metadata[k][0] != metadata[d][0] for k, d in assignment.items()):
        raise ValueError("Must use a different image within the same acquisition")
    return assignment


def phase_features(keys, proposals, vh, vv, donors):
    matrix, valid = [], []
    for k in keys:
        donor = donors[k]
        a, b = amplitudes(vv/(donor + ".npy")), amplitudes(vh/(donor + ".npy"))
        for box, rank in zip(proposals[k]["boxes"], proposals[k]["scores"]):
            terms, ok = feature(box, rank, a, b)
            matrix.append(terms[3:])
            valid.append(ok)
    return np.asarray(matrix), np.asarray(valid)


def features(keys, boxes, metadata, power_vh, power_vv, phase_vh, phase_vv):
    baseline, base_ok, owners = extract(keys, boxes, power_vv, power_vh)
    control = shifted_donors(metadata)
    correct, ok = phase_features(keys, boxes, phase_vh, phase_vv, {k:k for k in keys})
    shuffled, shuffle_ok = phase_features(keys, boxes, phase_vh, phase_vv, control)
    matrices = {"power": (baseline, base_ok),
                "paired": (np.column_stack((baseline, correct)), base_ok & ok),
                "shuffled": (np.column_stack((baseline, shuffled)), base_ok & shuffle_ok)}
    if [x.shape[1] for x, _ in matrices.values()] != [13, 23, 23]:
        raise ValueError("Incorrect feature count")
    extra = dict(charts=len(keys), candidates=len(owners),
                 mismatched_cross_swath_charts=sum(metadata[k][1] != metadata[d][1] for k, d in control.items()),
                 invalid_by_mode={m:int((~mask).sum()) for m, (_,mask) in matrices.items()})
    return matrices, owners, extra


def train(a):
    records = read(a.records)
    train_boxes = read(a.train_boxes)
    ids = sorted(train_boxes, key=int)
    metadata = {}
    for r in records:
        root = ET.parse(r["xml"])
        metadata[r["id"]] = (r["scene"], root.findtext("SARData/SLCSwath"))
    scenes = sorted({scene for scene, _ in metadata.values()})
    if len(scenes) != 10 or len(ids) != 240 or set(ids) != set(metadata):
        raise ValueError("Unexpected training partition")
    mats, owners, train_info = features(ids, train_boxes, metadata, a.power_vh_train, a.power_vv_train,
                                       a.phase_vh_train, a.phase_vv_train)
    if a.shared_support_only:
        # All fits and held-out score fallbacks now use exactly the same candidate mask.
        common = np.logical_and.reduce([keep for _, keep in mats.values()])
        mats = {m:(mat, common) for m, (mat, _) in mats.items()}
    groups = np.array([metadata[k][0] for k in owners])
    roles = training_targets(records, train_boxes)
    roles = np.concatenate([roles[k] for k in ids])
    orig = np.concatenate([train_boxes[k]["scores"] for k in ids])
    folds = {}
    for scene in scenes:
        held = groups == scene
        fold_keys = [k for k in ids if metadata[k][0] == scene]
        fold_records = [r for r in records if r["scene"] == scene]
        output = {}
        for mode, (mat, ok) in mats.items():
            scaler, estimator = fit(mat, roles, ok & ~held)
            probs = score(mat[held], scaler, estimator, orig[held], ok[held])
            output[mode] = ap(fold_records, replace_scores(fold_keys, train_boxes, probs))
        folds[scene] = output
    means = {m: float(np.mean([v[m] for v in folds.values()])) for m in mats}
    if a.shared_support_only:
        diag = dict(split="train_only", valid_in_all=int(common.sum()), candidates=len(common),
                    heldout_unavailable="use original score in all three models", macro_ap=means, folds=folds)
        a.summary.write_text(json.dumps(diag, indent=2)+"\n", encoding="utf8")
        print("Common training support", means, flush=True)
        return
    stored = read(a.power_fit)["macro_ap"]["dual"]
    if abs(stored - means["power"]) > 1.e-8:
        raise ValueError("Power baseline failed to reproduce")
    chosen = "paired" if means["paired"] >= means["power"]+.005 and means["paired"] > means["shuffled"] else "power"
    models = {m: fit(mat, roles, ok) for m, (mat, ok) in mats.items()}
    info = dict(train=train_info, train_roles=dict(Counter(roles)), names_13=FIELDS, extra_phase_names_10=FIELDS[3:],
                folds=folds, macro_ap=means, chosen=chosen,
                better_than_power=sum(v["paired"] > v["power"] for v in folds.values()),
                better_than_shuffle=sum(v["paired"] > v["shuffled"] for v in folds.values()))
    a.summary.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    print("Train-only decision", means, chosen, flush=True)
    val_boxes = read(a.val_boxes)
    keys = sorted(val_boxes, key=int)
    val_meta = {}
    for k in keys:
        with np.load(a.headers/(k + ".npz"), allow_pickle=False) as bundle:
            header = ET.fromstring(str(bundle["header"].item()))
        val_meta[k] = (header.findtext("SARData/SARProduct"), header.findtext("SARData/SLCSwath"))
    if len(keys) != 311 or set(keys) & set(ids) or {x[0] for x in val_meta.values()} & set(scenes):
        raise ValueError("Unexpected validation partition")
    vm, _, info["validation"] = features(keys, val_boxes, val_meta, a.power_vh_val, a.power_vv_val,
                                         a.phase_vh_val, a.phase_vv_val)
    orig = np.concatenate([val_boxes[k]["scores"] for k in keys])
    a.out.mkdir(parents=True, exist_ok=True)
    for mode, (mat, ok) in vm.items():
        preds = replace_scores(keys, val_boxes, score(mat, *models[mode], orig, ok))
        if mode == "power" and preds != read(a.power_reference):
            raise ValueError("Recomputed power baseline changed any score or box")
        (a.out/(mode + ".json")).write_text(json.dumps(preds, separators=(",", ":")), encoding="utf8")
    info["validation_power_scores_and_boxes_exact_match"] = True
    a.summary.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "train-boxes", "val-boxes", "headers", "power-fit", "power-reference", "out", "summary"):
        p.add_argument("--"+name, type=Path, required=True)
    for signal in ("power", "phase"):
        for pol in ("vh","vv"):
            for split in ("train","val"):
                p.add_argument("--"+"-".join((signal,pol,split)), type=Path, required=True)
    p.add_argument("--shared-support-only", action="store_true")
    train(p.parse_args())
