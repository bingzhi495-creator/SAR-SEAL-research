"""Blind, fixed-grid slow-time/range scan of every measured public validation patch."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import torch

from weak_rank import build_trunk, extract_features, native_model, spectrum
from source_roles import read_roles, source_object, shore_bin


def starts(n, size, step):
    if n < size:
        raise ValueError("Input too small for fixed scan")
    return np.unique(np.r_[np.arange(0, n-size+1, step), n-size])


def nms(scores, points):
    order = np.argsort(-scores, kind="stable")
    kept = []
    while len(order) and len(kept) < 32:
        pick = order[0]
        kept.append((float(scores[pick]), int(points[pick, 0]), int(points[pick, 1])))
        delta = np.abs(points[order] - points[pick])
        order = order[(delta[:, 0] > 96) | (delta[:, 1] > 24)]
    return kept


def build_models(args, device):
    model = native_model().to(device).eval()
    m = torch.load(args.checkpoints / "native_cnn.pt", map_location=device, weights_only=True)
    model.load_state_dict(m["weights"])
    heads = {}
    for kind, w in [("coco_probe", args.coco_weights), ("sar_probe", args.sar_weights)]:
        rec = torch.load(args.checkpoints / (kind+".pt"), map_location=device, weights_only=True)
        trunk = build_trunk(w, device)
        head = torch.nn.Linear(512, 1).to(device).eval()
        head.load_state_dict(rec["weights"])
        group = [(kind, head, rec["feature_center"], rec["feature_scale"])]
        if kind == "sar_probe" and args.include_hard:
            hard = torch.load(args.checkpoints / "sar_hard.pt", map_location=device, weights_only=True)
            alternative = torch.nn.Linear(512, 1).to(device).eval()
            alternative.load_state_dict(hard["weights"])
            group.append(("sar_hard", alternative, hard["feature_center"], hard["feature_scale"]))
        heads[kind] = trunk, group
    return model, heads, m["power_db_clip"]


@torch.inference_mode()
def scan(rc, model, probes, db_clip, device):
    """Predict without XML, training region coordinates, or patch identifiers."""
    rows, cols = starts(rc.shape[0], 64, 32), starts(rc.shape[1], 32, 8)
    powers = np.stack([spectrum(rc[t:t+64, :]) for t in rows])
    windows = np.lib.stride_tricks.sliding_window_view(powers, 32, axis=2)
    windows = windows[:, :, cols, :].transpose(0, 2, 1, 3).copy()
    r, c = np.meshgrid(rows+32, cols+16, indexing="ij")
    coords = np.stack([r.reshape(-1), c.reshape(-1)], axis=1)
    results = {}
    distance = np.abs(cols[None, :] - cols[:, None])
    for name, raw in [("mean_contrast", windows.mean(axis=(2, 3))),
                      ("p95_contrast", np.percentile(windows.mean(axis=2), 95, axis=2))]:
        power_db = 10*np.log10(np.maximum(raw, 1e-20))
        ref = np.stack([np.median(power_db[:, (d>=32) & (d<=96)], axis=1) for d in distance], axis=1)
        results[name] = nms((power_db-ref).reshape(-1), coords)
    lo, hi = db_clip
    x = torch.from_numpy(windows.reshape(-1, 1, 64, 32)).to(device)
    x = ((10*torch.log10(x.clamp_min(1e-20)) - lo) / (hi-lo)).clamp(0,1)
    scores = torch.cat([model(chunk).flatten() for chunk in x.split(128)]).cpu().numpy()
    results["native_cnn"] = nms(scores, coords)
    for trunk, group in probes.values():
        features = torch.cat(extract_features(trunk, x.split(128), device)).to(device)
        for name, head, center, scale in group:
            scores = head((features - center) / scale)
            results[name] = nms(scores.flatten().cpu().numpy(), coords)
    return results


def annotations(xml_file, shape, reference):
    root = ET.parse(xml_file)
    scene = root.findtext("./SARData/SARProduct")
    truth = []
    high_unlocated = 0
    for i, ship in enumerate(root.findall(".//List_of_ships/Ship")):
        obj = source_object(ship, scene, root.findtext("./SARData/SLCSwath"), reference)
        high = obj is not None and obj["confidence"] == "HIGH"
        tag = "positive" if high and obj["is_vessel"] is True else "nonship" if high and obj["is_vessel"] is False else "uncertain"
        pos = ship.find("BoundingBox_RC_Local")
        coords = []
        if pos is not None:
            try:
                coords = [int(pos.findtext(k)) for k in ("Top", "Bottom", "Left", "Right")]
            except (TypeError, ValueError):
                pass
        if len(coords) != 4 or not (0 <= coords[0] <= coords[1] < shape[0] and 0 <= coords[2] <= coords[3] < shape[1]):
            high_unlocated += tag == "positive"
            continue
        line = ship.findtext("Centroid_Position/SARData_Line")
        col = ship.findtext("Centroid_Position/SARData_Sample")
        ident = (scene, obj["detect_id"], shore_bin(obj)) if obj is not None else (scene, line, col)
        truth.append((coords, tag, ident))
    return truth, scene, high_unlocated


def annotate_proposals(proposals, objects):
    used = set()
    annotated = []
    for conf, t, x in proposals:
        overlaps = [(j, tag, ident) for j, ((top, bottom, left, right), tag, ident) in enumerate(objects)
                    if top <= t <= bottom and left <= x <= right]
        categories = {tag for _, tag, _ in overlaps}
        target_id = None
        if categories == {"positive"}:
            open_targets = [(j, ident) for j, _, ident in overlaps if j not in used]
            if open_targets:
                # Nearest normalized center resolves overlapping same-class reference supports.
                def distance(item):
                    top, bottom, left, right = objects[item[0]][0]
                    return ((2*t-top-bottom)/max(1,bottom-top))**2 + ((2*x-left-right)/max(1,right-left))**2
                j, target_id = min(open_targets, key=distance)
                used.add(j)
                status = "hit"
            else:
                status = "duplicate"
        elif categories == {"nonship"} and len({o[2] for o in overlaps})==1:
            status = "known_nonship"
            target_id = overlaps[0][2]
        elif categories:
            status = "ambiguous"
        else:
            status = "unadjudicated"
        annotated.append((conf, status, target_id))
    return annotated


def curve(rows, high_total):
    """Evaluate complete score-tie groups on a development set."""
    ranked = sorted(rows, key=lambda row: -row[0])
    unique = set()
    nonships = set()
    counts = Counter()
    first80 = None
    best90 = None
    top80of90 = None
    last = None
    for i, (score, label, ident) in enumerate(ranked, 1):
        counts[label] += 1
        if label == "hit":
            unique.add(ident)
        if label == "known_nonship":
            nonships.add(ident)
        if i < len(ranked) and score == ranked[i][0]:
            continue
        rec = counts["hit"] / high_total if high_total else 0.0
        frac = counts["hit"] / i
        last = {"threshold": score, "outputs": i, "hit": counts["hit"], "duplicate": counts["duplicate"],
                "known_nonship": counts["known_nonship"], "ambiguous": counts["ambiguous"],
                "unadjudicated": counts["unadjudicated"], "weak_recall": rec,
                "fraction_hitting_publisher_ship": frac, "unique_publisher_centers_hit": len(unique),
                "unique_source_nonship_ids": len(nonships),
                "unique_source_nonships_by_shore": dict(Counter(event[2] for event in nonships)),
                "unique_source_ships_by_shore": dict(Counter(event[2] for event in unique))}
        if first80 is None and rec >= 0.8:
            first80 = last
        if frac >= 0.9 and (best90 is None or rec > best90["weak_recall"]):
            best90 = last
        if frac >= .9 and rec >= .8 and top80of90 is None:
            top80of90 = last
    return {"first_recall_80": first80, "best_recall_at_hit_fraction_90": best90,
            "first_to_meet_both_proxy_targets": top80of90, "at_full_candidate_budget": last}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("val", type=Path)
    cli.add_argument("checkpoints", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--coco-weights", type=Path, required=True)
    cli.add_argument("--sar-weights", type=Path, required=True)
    cli.add_argument("--roles", type=Path, required=True)
    cli.add_argument("--include-hard", action="store_true")
    cli.add_argument("--private-proposals", type=Path)
    args = cli.parse_args()
    reference = read_roles(args.roles)
    export = []
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, heads, db_clip = build_models(args, device)
    cohort = sorted(args.val.glob("*-vh-*-VD_*_rescaled.npy"))
    if len(cohort) != 311:
        raise ValueError("Expected all 311 public VH validation patches")
    pred_rows = defaultdict(lambda: defaultdict(list))
    gt_count = Counter()
    images = Counter()
    unique = defaultdict(set)
    no_rect = Counter()
    grid_unreachable = Counter()
    for i, path in enumerate(cohort, 1):
        idx = re.search(r"-VD_(\d+)_rescaled", path.name)[1]
        rc = np.load(path, allow_pickle=False)
        if rc.ndim != 2 or not np.iscomplexobj(rc) or not np.isfinite(rc).all():
            raise ValueError("Unexpected array in complete validation set")
        proposals = scan(rc, model, heads, db_clip, device)
        if args.private_proposals:
            export.append({"id": idx, "predictions": proposals})
        objects, scene, unlocated = annotations(args.val / f"DB_OPENSAR_VD_{idx}.xml", rc.shape, reference)
        positives = [o for o in objects if o[1] == "positive"]
        xs = starts(rc.shape[1],32,8) + 16
        ts = starts(rc.shape[0],64,32) + 32
        unreachable = sum(not (((xs>=left)&(xs<=right)).any() and ((ts>=top)&(ts<=bottom)).any())
                          for (top,bottom,left,right), _, _ in positives)
        for key in ("all", scene):
            images[key] += 1
            gt_count[key] += len(positives)
            no_rect[key] += unlocated
            grid_unreachable[key] += unreachable
            unique[key].update(item[2] for item in positives)
        for name, vals in proposals.items():
            annotations_out = annotate_proposals(vals, objects)
            pred_rows[name]["all"].extend(annotations_out)
            pred_rows[name][scene].extend(annotations_out)
        if i % 50 == 0:
            print("completed validation patches", i, flush=True)
    result = {
        "domain": "time-indexed local range-Doppler, publisher-validation VH",
        "independent_engineering_scores": None,
        "images": dict(images), "high_ship_boxes_with_rc_support": dict(gt_count),
        "additional_high_ship_boxes_without_valid_rc_support": dict(no_rect),
        "valid_boxes_with_no_grid_center": dict(grid_unreachable),
        "unique_publisher_centers_with_rc_support": {k:len(v) for k,v in unique.items()},
        "methods": {m:{k:curve(rows,gt_count[k]) for k,rows in per.items()} for m,per in pred_rows.items()},
    }
    if args.private_proposals:
        args.private_proposals.write_text(json.dumps(export,separators=(",",":")),encoding="utf-8")
    args.output.write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")
    print("validation", result["images"], result["high_ship_boxes_with_rc_support"])
    for m,v in result["methods"].items():
        print(m, v["all"]["first_recall_80"], flush=True)


if __name__ == "__main__":
    main()
