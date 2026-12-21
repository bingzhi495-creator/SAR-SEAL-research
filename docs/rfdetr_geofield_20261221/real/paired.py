"""Compare local to controls on fixed detector-specific matches.

Example: python paired.py --reports 5202=dev5202.json 5203=dev5203.json --out paired.json
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def interval(values):
    # A source, not a chip or detection, is the resampling unit.
    values = np.asarray(values, float)
    n = len(values)
    boot = np.random.default_rng(5217).choice(values, (4096, n)).mean(axis=1)
    return dict(groups=n, delta=float(values.mean()),
                bootstrap95=np.quantile(boot, [.025, .975]).tolist() if n > 1 else None)


def contrast(report, left, right):
    a, b = (report["arms"][name] for name in (left, right))
    ap = {k: v - b["coco"][k] for k, v in a["coco"].items()
          if v is not None and b["coco"][k] is not None}
    grouped, detail = {}, {}
    for stratum, counts in report["fixed_pairs_by_group"].items():
        if not counts:
            continue
        x, y = (arm["continuous_iou_by_group"][stratum] for arm in (a, b))
        if not x.keys() == y.keys() == counts.keys():
            raise ValueError("Source groups differ between methods")
        d = {g: x[g] - y[g] for g in sorted(counts, key=int)}
        item = interval(list(d.values()))
        expected = (a["by_stratum"][stratum]["group_equal_iou"] -
                    b["by_stratum"][stratum]["group_equal_iou"])
        if abs(item["delta"] - expected) > 1e-9:
            raise ValueError("Inconsistent group weighting")
        detail[stratum] = dict(fixed_pairs=sum(counts.values()), **item)
        grouped[stratum] = d
    return dict(coco_delta=ap, continuous_iou=detail), grouped


def compare(reports, left, right):
    rows, diffs = {}, {}
    for seed, report in reports.items():
        if left in report["arms"] and right in report["arms"]:
            rows[seed], diffs[seed] = contrast(report, left, right)
    if not rows:
        return None
    result = dict(within_detector=rows)
    if len(rows) == 1:
        return result
    shared = set.intersection(*(set(v) for v in diffs.values()))
    pooled, interaction = {}, {}
    for stratum in sorted(shared):
        groups = sorted(set.intersection(*(set(v[stratum]) for v in diffs.values())), key=int)
        if not groups:
            continue
        matrix = np.array([[d[stratum][g] for g in groups] for d in diffs.values()])
        pooled[stratum] = interval(matrix.mean(axis=0))
        if len(rows) == 2:
            interaction[stratum] = interval(matrix[1] - matrix[0])
    result["mean_effect_common_groups"] = pooled
    if interaction:
        first, second = rows.keys()
        result[f"effect_{second}_minus_{first}_common_groups"] = interaction
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", nargs="+", required=True, help="seed=metrics.json")
    p.add_argument("--target", default="local")
    p.add_argument("--controls", nargs="+", default=["base", "image", "last", "uniform", "local3"])
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    reports, hashes = {}, {}
    for spec in args.reports:
        seed, path = spec.split("=", 1)
        raw = Path(path).read_bytes()
        report = json.loads(raw)
        if seed in reports or report["reference"] != "base" or "fixed_pairs_by_group" not in report:
            raise ValueError("Pass one metrics.py output per detector with base as the first arm")
        reports[seed], hashes[seed] = report, sha256(raw).hexdigest()
    keys = ("split", "images", "gt", "valid_polygons", "units", "background_sd_q75")
    if any(len({r[k] for r in reports.values()}) != 1 for k in keys):
        raise ValueError("Different evaluation populations or subgroup definitions")
    if len({r["arms"]["base"]["predictions_sha256"] for r in reports.values()}) != len(reports):
        raise ValueError("Duplicate baseline prediction stream")
    contrasts = {}
    for right in args.controls:
        if right != args.target:
            result = compare(reports, args.target, right)
            if result is not None:
                contrasts[f"{args.target}_minus_{right}"] = result
    if not contrasts:
        raise ValueError("No requested pairs found")
    output = dict(split=report["split"], reports_sha256=hashes,
                  notes=["Differences in percentage points. Each detector fixes its own base .50 matches.",
                         "Paired continuous IoU is an equal-weight mean of within-source mean differences.",
                         "Cross-detector summaries average or subtract effects on shared source groups, not identical ships.",
                         "Percentile 95% intervals use 4096 paired source draws with seed 5217, conditional on fitted models.",
                         "No AP or training uncertainty interval. Subgroup results are exploratory."],
                  contrasts=contrasts)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for name, pair in contrasts.items():
        for seed, result in pair["within_detector"].items():
            print(name, seed, "AP", result["coco_delta"]["AP"],
                  "all valid continuous IoU", result["continuous_iou"]["all_valid"])


if __name__ == "__main__":
    main()
