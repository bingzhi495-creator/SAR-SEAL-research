"""Train and evaluate ranking of weak RC support on actual range-Doppler signal."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet50


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def candidates(box, all_boxes, shape):
    top, bottom, left, right = box
    t = (top + bottom - 1) // 2 - 32
    x = (left + right - 1) // 2 - 16
    starts = [("authored", t, x), ("time_before", top - 8 - 64, x),
              ("time_after", bottom + 8, x), ("range_left", t, left - 4 - 32),
              ("range_right", t, right + 4)]
    valid = []
    for name, row, col in starts:
        rect = row, row + 64, col, col + 32
        inside = 0 <= row and row + 64 <= shape[0] and 0 <= col and col + 32 <= shape[1]
        conflicts = any(overlaps(rect, b) for b in all_boxes if b != box or name != "authored")
        if name == "authored" and (not inside or conflicts):
            return []
        if inside and not conflicts:
            valid.append((name, rect))
    return valid


def spectrum(block):
    z = np.hanning(block.shape[0])[:, None] * block
    fft = np.fft.fftshift(np.fft.fft(z, axis=0, norm="ortho"), axes=0)
    return np.square(np.abs(fft)).astype("float32")


def rank_summary(scores, names):
    values = np.asarray(scores)
    top = float(np.max(values))
    result = {"rank1": 1.0 / np.sum(values == top) if values[0] == top else 0.0,
              "random_rank1": 1.0 / len(names)}
    win = (values[0] > values[1:]).astype(float) + 0.5 * (values[0] == values[1:])
    result["pair_win"] = float(win.mean())
    for kind in ("time", "range"):
        eligible = [i for i, name in enumerate(names[1:]) if name.startswith(kind)]
        if eligible:
            result[kind + "_pair_win"] = float(win[eligible].mean())
    return result


@dataclass
class Bag:
    scene: str
    patch: int
    names: list
    power: np.ndarray


def load_bags(directory, subset=None):
    bags = []
    counters = Counter()
    scenes = set()
    seen_centers = set()
    loaded_ids = set()
    for path in sorted(directory.glob("*-vh-*-VD_*_rescaled.npy")) if subset != set() else []:
        match = re.search(r"-VD_(\d+)_rescaled", path.name)
        idx = int(match[1])
        if subset is not None and idx not in subset:
            continue
        if idx in loaded_ids:
            raise ValueError(f"Multiple signal files for published patch {idx}")
        xml_file = directory / f"DB_OPENSAR_VD_{idx}.xml"
        if not xml_file.is_file():
            counters["awaiting_xml"] += 1
            continue
        loaded_ids.add(idx)
        label = ET.parse(xml_file)
        scene = label.findtext("./SARData/SARProduct")
        source_meta = re.search(r"(s1[abcd])-iw-raw-.*?-(\d{8}t\d{6})-\d{8}t\d{6}-(\d{6})-.*-IW(\d+)-VD_", path.name, re.I)
        label_meta = re.search(r"(S1[ABCD])_IW_SLC_.*?_(\d{8}T\d{6})_\d{8}T\d{6}_(\d{6})_", scene or "", re.I)
        if not source_meta or not label_meta:
            raise ValueError("Unexpected acquisition identifier in " + path.name)
        time_format = "%Y%m%dT%H%M%S"
        delta = datetime.strptime(source_meta[2].upper(), time_format) - datetime.strptime(label_meta[2].upper(), time_format)
        if (source_meta[1].upper() != label_meta[1].upper() or source_meta[3] != label_meta[3]
                or abs(delta.total_seconds()) > 180 or source_meta[4] != label.findtext("./SARData/SLCSwath")):
            raise ValueError("RC and XML acquisition/swath disagree for " + path.name)
        acquisition = f"{label_meta[1].upper()}_{label_meta[2][:8]}_{label_meta[3]}"
        scenes.add(acquisition)
        counters["paired_patches"] += 1
        signal = np.load(path, allow_pickle=False)
        if signal.ndim != 2 or not np.iscomplexobj(signal) or not np.isfinite(signal).all():
            raise ValueError("Invalid complex RC array: " + path.name)
        boxes = []
        positives = []
        geometry_incomplete = False
        for ship in label.findall(".//List_of_ships/Ship"):
            elem = ship.find("BoundingBox_RC_Local")
            if elem is None:
                geometry_incomplete = True
                continue
            top, bottom, left, right = (int(elem.findtext(k)) for k in ("Top", "Bottom", "Left", "Right"))
            box = top, bottom + 1, left, right + 1
            if top > bottom or left > right:
                geometry_incomplete = True
                continue
            boxes.append(box)
            if (ship.findtext("Is_Vessel", "").lower() == "true" and
                    ship.findtext("Confidence", "").upper() == "HIGH"):
                line = ship.findtext("Centroid_Position/SARData_Line")
                sample = ship.findtext("Centroid_Position/SARData_Sample")
                center_id = (scene, line, sample) if line and sample else None
                positives.append((box, center_id))
        counters["authored_high_boxes"] += len(positives)
        if geometry_incomplete:
            counters["incomplete_geometry_patches"] += 1
            continue
        for box, center_id in positives:
            if center_id is None or center_id in seen_centers:
                counters["missing_or_duplicate_source_centroids"] += 1
                continue
            if not (0 <= box[0] < box[1] <= signal.shape[0] and 0 <= box[2] < box[3] <= signal.shape[1]) or boxes.count(box) > 1:
                counters["invalid_or_duplicated_boxes"] += 1
                continue
            pair = candidates(box, boxes, signal.shape)
            if len(pair) < 2:
                counters["missing_feasible_candidates"] += 1
                continue
            powers = []
            for _, (t, b, l, r) in pair:
                patch = signal[t:b, l:r]
                if np.count_nonzero(patch) < 0.9 * patch.size:
                    break
                powers.append(spectrum(patch))
            if len(powers) != len(pair):
                counters["low_valid_support"] += 1
                continue
            seen_centers.add(center_id)
            bags.append(Bag(acquisition, idx, [n for n, rect in pair], np.stack(powers)))
    counters["eligible_bags"] = len(bags)
    counters["eligible_patches"] = len({b.patch for b in bags})
    if subset is not None and loaded_ids != subset:
        raise ValueError("Some registered RC/XML pairs could not be loaded")
    return bags, dict(counters), scenes, sorted(loaded_ids)


def metrics_for(bags, scores):
    grouped = defaultdict(list)
    for bag, values in zip(bags, scores):
        record = rank_summary(values, bag.names)
        grouped[bag.scene].append(record)
        grouped["all"].append(record)
    result = {}
    for key, rows in grouped.items():
        metrics = {}
        for name in sorted(set().union(*(r.keys() for r in rows))):
            values = [row[name] for row in rows if name in row]
            metrics[name] = {"n_bags": len(values), "mean": float(np.mean(values))}
        result[key] = metrics
    return result


def scene_stats(bags):
    chunks = [10 * np.log10(np.maximum(b.power, 1e-20)) for b in bags]
    sample = np.concatenate([w.reshape(-1)[::8] for w in chunks])
    lo, hi = np.percentile(sample, [1, 99])
    if not hi > lo:
        raise ValueError("Degenerate training power reference")
    return float(lo), float(hi)


def preprocess(bag, lo, hi):
    db = 10 * np.log10(np.maximum(bag.power, 1e-20))
    return torch.tensor(np.clip((db - lo) / (hi - lo), 0, 1)).unsqueeze(1)


def build_trunk(weights, device):
    model = resnet50(weights=None)
    prefix = "backbone.body."
    state = torch.load(weights, map_location="cpu", weights_only=True)
    body_keys = {k[len(prefix):]: t for k, t in state.items() if k.startswith(prefix)}
    if not body_keys:
        raise ValueError("Expected torchvision detection ResNet weights")
    missing, extra = model.load_state_dict(body_keys, strict=False)
    if set(missing) - {"fc.bias", "fc.weight"} or extra:
        raise ValueError(f"Backbone key mismatch {missing} {extra}")
    trunk = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool, model.layer1,
                          model.layer2, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
    return trunk.to(device).eval()


def extract_features(trunk, tensors, device):
    means = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    stds = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    features = []
    with torch.inference_mode():
        for x in tensors:
            z = F.interpolate(x.to(device), size=(96, 48), mode="bilinear", align_corners=False)
            features.append(trunk((z - means) / stds).cpu())
    return features


def native_model():
    return nn.Sequential(nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
                         nn.Conv2d(12, 24, 3, padding=1), nn.ReLU(),
                         nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(96, 1))


def fit_and_score(network, bag_features, train_n, steps, seed, device):
    network.to(device)
    opt = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=.01)
    rng = np.random.default_rng(seed)
    traces = []
    for step in range(steps):
        chosen = rng.integers(train_n, size=8)
        selected = [bag_features[i] for i in chosen]
        flat = torch.cat(selected).to(device)
        logits = network(flat).flatten().split([len(g) for g in selected])
        loss = torch.stack([torch.logsumexp(v, dim=0) - v[0] for v in logits]).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite bag loss")
        opt.zero_grad()
        loss.backward()
        opt.step()
        traces.append(loss.item())
    with torch.inference_mode():
        scores = [network(x.to(device)).flatten().cpu().numpy() for x in bag_features]
    return scores, {"initial_10_loss": float(np.mean(traces[:10])), "final_10_loss": float(np.mean(traces[-10:]))}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--coco-weights", type=Path, required=True)
    p.add_argument("--sar-weights", type=Path, required=True)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--cohort", type=Path, help="Prior aggregate result or explicit split-to-ID JSON for an exact input cohort")
    p.add_argument("--checkpoint-dir", type=Path, help="Optional private output for the fitted candidate score models")
    return p.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = ("train", "val", "test")
    subset = json.loads(args.cohort.read_text(encoding="utf-8")) if args.cohort else None
    if subset and "groups" in subset:
        subset = {s: subset["groups"][s]["input_patch_ids"] for s in splits}
    groups = {s: load_bags(args.input / s, set(subset[s]) if subset else None) for s in splits}
    if args.checkpoint_dir:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=False)
    for i, name in enumerate(splits):
        if any(groups[name][2] & groups[other][2] for other in splits[:i]):
            raise ValueError("Raw acquisition shared between publisher groupings")
    train = groups["train"][0]
    if not train or not any(groups[s][0] for s in ("val", "test")):
        raise ValueError("Need eligible weak supports in train and an independent holdout.")
    all_bags = [b for split in splits for b in groups[split][0]]
    lo, hi = scene_stats(train)
    xs = [preprocess(b, lo, hi) for b in all_bags]
    methods = {}
    methods["mean_power"] = [b.power.mean(axis=(1, 2)) for b in all_bags]
    methods["range_p95"] = [np.percentile(b.power.mean(axis=1), 95, axis=1) for b in all_bags]
    losses = {}
    for method, weights in (("native_cnn", None), ("coco_probe", args.coco_weights), ("sar_probe", args.sar_weights)):
        torch.manual_seed(args.seed)
        if weights is None:
            features, model = xs, native_model()
        else:
            features = extract_features(build_trunk(weights, device), xs, device)
            reference = torch.cat(features[:len(train)])
            center, scale = reference.mean(0), reference.std(0, unbiased=False).clamp_min(1e-3)
            features = [(v - center) / scale for v in features]
            torch.manual_seed(args.seed)
            model = nn.Linear(features[0].shape[-1], 1)
        methods[method], losses[method] = fit_and_score(model, features, len(train), args.steps, args.seed, device)
        if args.checkpoint_dir:
            model_record = {"method": method, "power_db_clip": [lo, hi], "weights": model.cpu().state_dict(),
                            "seed": args.seed, "steps": args.steps}
            if weights is not None:
                model_record.update(feature_center=center.cpu(), feature_scale=scale.cpu())
            torch.save(model_record, args.checkpoint_dir / (method + ".pt"))
    results = {}
    offsets = np.cumsum([0] + [len(groups[s][0]) for s in splits])
    for i, split in enumerate(splits):
        bags = groups[split][0]
        results[split] = {
            "intake": groups[split][1],
            "acquisitions": sorted(groups[split][2]),
            "input_patch_ids": groups[split][3],
            "eligible_public_patch_ids": sorted({bag.patch for bag in bags}),
            "rank": {k: metrics_for(bags, v[offsets[i]:offsets[i+1]]) for k, v in methods.items()},
        }
    report = {"task": "weak publisher support ranking with unverified alternatives",
              "seed": args.seed, "updates_per_learned_condition": args.steps,
              "train_db_limits": [lo, hi], "losses": losses,
              "torch_version": torch.__version__, "device": str(device), "groups": results,
              "independent_vessel_search_metrics": None}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({k: v["intake"] for k, v in results.items()})
    for k, v in results.items():
        print(k, {method: by_scene.get("all", {}).get("pair_win") for method, by_scene in v["rank"].items()})


if __name__ == "__main__":
    main()
