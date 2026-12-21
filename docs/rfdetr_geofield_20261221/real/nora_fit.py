"""FIT109-only refitting for the 5202 NORA experiment. Imported by nora.py."""
from collections import Counter
import hashlib
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from pycocotools import mask as codec


def run_base(a, cohort, fit_dir):
    """Run the original driver with its independent FIT-only capture receipt."""
    actual = a.code / "RFDETR_MATCHED_POINT_FORMAL_20261120/run_fit109.py"
    receipt_sha = "7f3f6dd112d287623360c8e3a174bae3a12a039c7f5505e4bf7c5d76b2e5ed6f"
    a.out.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, "-I", "-B", "-X", "utf8", str(actual),
        "--capture", str(a.capture),
        "--acceptance", str(a.capture.parents[1] / "INDEPENDENT_RESULT_SAFE.json"),
        "--acceptance-sha256", receipt_sha,
        "--source-cohort", str(cohort),
        "--fit-images", str(fit_dir),
        "--fit-gt", str(fit_dir / "_annotations.coco.json"),
        "--code", str(a.code),
        "--posterior", str(a.code / "RFDETR_MATCHED_POINT_REFINEMENT_20261120/adapter.py"),
        "--spot-source", str(a.code / "RFDETR_CORE36_MATCHED_POINT_SPOT_20261120"),
        "--shapely-site", str(a.shapely_site),
        "--output", str(a.out / "base_5fold"),
    ], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))


def setup(a, loader):
    global ctx, args
    ctx = loader(a)
    args = a


def prepare_one(item):
    """Retain strict sign parity, even on a rare GPU/CPU interpolation tie."""
    repairs = []

    def posterior(pt, logits, hw, stock):
        try:
            return ctx.post.native_probability(pt, logits, hw, stock)
        except ValueError as err:
            if str(err) != "Exact native stock parity" or not args.cuda_repair:
                raise
        with torch.no_grad():
            y = torch.nn.functional.interpolate(logits[:, None].cuda(), size=hw,
                    mode="bilinear", align_corners=False)[:, 0]
            mask = (y > 0).cpu()
            if not torch.equal(mask, stock):
                raise ValueError("Original CUDA sign disagreement")
            repairs.append(hashlib.sha256(logits.numpy().tobytes()).hexdigest())
            return y.sigmoid().cpu(), mask

    data, counts, seal = ctx.spot.prepare(args, [item], ctx.step, ctx.feat,
                            SimpleNamespace(native_probability=posterior), np, torch, codec)
    return data[0], counts, seal, repairs


def run_fit(a, cohort, fit_dir, loader, checked):
    from concurrent.futures import ProcessPoolExecutor

    started = time.monotonic()
    source = json.loads(checked(cohort, "70e9a0e8fb30f5ba70b48b9067c1b95d07bfec23d6b248d92c5983727acceb6e"))
    core = sorted((r for r in source["images"] if r["core"]),
                  key=lambda r: (r["decoded_rgb_sha256"], r["image_id"]))
    groups = [r["group"] for r in core]
    if not source["fit_only"] or len(core) != 109 or len(set(groups)) != len(core):
        raise ValueError("Original FIT109 support")
    a.fit_images, a.fit_gt = fit_dir, fit_dir / "_annotations.coco.json"
    q = (a.capture / "QUERIES_PRIVATE.jsonl").read_bytes()
    roster = []
    for i, (item, line) in enumerate(zip(core, q.splitlines(), strict=True), 1):
        block = json.loads(line)
        if item["image_id"] != block["image_id"]:
            raise ValueError("FIT image order")
        roster.append((item, i, block))
    data, counts, seal, repairs = [], Counter(), hashlib.sha256(), []
    with ProcessPoolExecutor(a.workers, initializer=setup, initargs=(a, loader)) as pool:
        for i, (row, audit, sha, patches) in enumerate(pool.map(prepare_one, roster), 1):
            data.append(row)
            counts.update(audit)
            seal.update(bytes.fromhex(sha))
            repairs.extend(patches)
            if i % 20 == 0 or i == 109:
                print("FIT109", i, dict(counts), round(time.monotonic() - started, 2), flush=True)
    ctx = loader(a)
    ctx.spot.need(counts["exact_original_masks"] == counts["eligible"], "Full FIT raster parity")
    out = a.out / "fit"
    out.mkdir()
    prelabel = ctx.spot.write(out / "PRELABEL_SAFE.json",
                  dict(images=109, features=dict(counts), feature_list_sha256=seal.hexdigest(),
                       capture_sha256=hashlib.sha256(q).hexdigest(), cuda_probability_repairs=len(repairs),
                       FIT=True, DEV=False, TEST=False, GT_opened=False))
    records, labels = ctx.spot.attach(a, data, ctx.step)
    heads = out / "POINT_HEADS_PRIVATE"
    heads.mkdir()
    audit = ctx.plan.fit_fixed_schedule(records, groups, heads, ctx.step, ctx.trainer)
    ctx.spot.need(len(audit) == 18 and all(row["steps"] == 200 and row["batch"] == 64 for row in audit),
                  "Three source seeds with five fixed source folds plus the all-FIT endpoints")
    result = dict(status="GEOFIELD_LOCAL_FIT109_NORA_COMPLETE", FIT=True, DEV=False, TEST=False, images=109,
                  source_seed_values=list(ctx.plan.SEEDS), prelabel_sha256=prelabel, preparation=dict(counts),
                  supervision=labels, head_updates=2 * len(audit) * ctx.plan.STEPS,
                  all_initializations=audit, seconds=time.monotonic() - started)
    ctx.spot.write(out / "RESULT_SAFE.json", result)
    print("FIT109 complete", labels, result["seconds"], flush=True)
