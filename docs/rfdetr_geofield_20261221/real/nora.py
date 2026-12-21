"""Read only closed 5202 inputs. Refit FIT109 and emit natural-count SU by native rank.

Use --mode base-fit to run the original run_fit109.py. Use --mode base to verify the
new bundles and replay the original DEV readout. For a new model use --mode
fit then --mode dev. No DEV labels are consumed here.

All calls take --root (project inputs), --out (shared directory for this
experiment) and --capture (one split's RF export directory). Run in order:
  --mode base-fit --capture OLD/FIT109_CONTROL/capture --shapely-site GEOS
  --mode base --capture OLD/DEV705_CONTROL/capture --archive PNG_ZIP --patch PATCH_JSON
  --mode fit --capture WORK/5202/fit/local --shapely-site GEOS
  --mode dev --capture WORK/5202/dev/local --archive PNG_ZIP --cuda-repair
The first two calls require historical closed inputs and the published sources.
Use PyTorch 2.10.0+cu130, NumPy 1.26.4 and Shapely 2.0.2 with GEOS 3.11.2.
Use CPU for point features, optimization and readout. A sign mismatch on the
new CUDA carrier alone permits rerendering the corresponding posterior on GPU.
Score each resulting JSONL directory using metrics.py after natural exit.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as codec

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nora_fit

STOCK = "STOCK_NATIVE_PREDICTIONS_PRIVATE.jsonl"
HEADS = "POINT_HEADS_PRIVATE"
SEEDS = (5217, 5218, 5219)
HIST = "RFDETR_CENTER5202_FIT109_POINT_MATCHED_ACTUAL_20261120_01"
HIST_DEV = "RFDETR_CENTER5202_DEV705_MATCHED_READOUT_ACTUAL_20261120_01"
FIT_DIR = "HRSID_FIT_NATIVE_COCO_LAYOUT_ACTUAL_PRIVATE_20261109_01/train"
COHORT = "HRSID_FIT_NATIVE_QUERY_RETENTION_ACTUAL_PRIVATE_20261109_01/COHORT_PRIVATE.json"
DEV = "HRSID_OFFICIAL_PNG_DEV705_AUDIT_ACTUAL_PRIVATE_20261109_01/DEV_IMAGE_ONLY_MANIFEST_PRIVATE.json"
QUERIES = "QUERIES_PRIVATE.jsonl"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path, sha):
    value = path.read_bytes()
    require(digest(value) == sha, path.name)
    return value


def encode(row):
    return (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()


def load_code(a):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    spot_dir = a.code / "RFDETR_CORE36_MATCHED_POINT_SPOT_20261120"
    formal = a.code / "RFDETR_MATCHED_POINT_FORMAL_20261120"
    sys.path[:0] = [str(formal), str(spot_dir)]
    import run_dev_readout as rd
    for name, sha in rd.PINS.items():
        checked((formal if name == "fit_plan.py" else spot_dir) / name, sha)
    import fit_plan as plan
    import fit_step as step
    import feature_adapter as feat
    import run_spot as spot
    dfine = a.code / "DFINE_SEG_EXTERNAL_BASELINE_FIT32_E24_20261112/e24"
    return SimpleNamespace(
        plan=plan, step=step, feat=feat, spot=spot, rd=rd,
        trainer=step.load_trainer(dfine / "fit109_paired_point/train_point.py"),
        pair=step.load(dfine / "fit109_paired_point/pair_math.py", spot.PAIR_SHA, "_pairs"),
        rank=step.load(dfine / "fit109_probability_rank/rank_math.py", spot.RANK_SHA, "_rank"),
        post=step.load(a.code / "RFDETR_MATCHED_POINT_REFINEMENT_20261120/adapter.py",
                       spot.ADAPTER_SHA, "_posterior"))


def base_refits(a):
    previous = json.loads(checked(a.root / HIST / "RESULT_SAFE.json",
                          "114ac529e2196fa4f60d8fe56e07381fb6814e0fdb09e7d5615626fd74a85f64"))
    current = json.loads((a.out / "base_5fold/RESULT_SAFE.json").read_bytes())
    for key in ("prelabel_sha256", "images", "source_seed_values", "head_updates",
                "supervision", "preparation", "detector_checkpoint_sha256"):
        require(current[key] == previous[key], "Base refit mismatch: " + key)
    items = previous["all_initializations"]
    require(len(items) == 18 and previous["head_updates"] == 7200, "Original FIT109 schedule")
    heads = {}
    for past, new in zip(items, current["all_initializations"], strict=True):
        for key in ("weights_sha256", "common_batch_sha256", "relative_weights", "seed", "fold", "steps"):
            require(past[key] == new[key], "FIT109 weight or schedule mismatch")
        path = a.out / "base_5fold" / HEADS / new["relative_weights"]
        checked(path, past["weights_sha256"])
        if new["fold"] is None:
            heads[new["seed"]] = (path, new["weights_sha256"])
    require(list(heads) == list(SEEDS), "Base seed order")
    return heads


def initialize(a, heads):
    global ctx, archive, models, args
    args = a
    ctx = load_code(a)
    archive = ZipFile(a.archive)
    models = {}
    for name, (path, sha) in heads.items():
        bundle, center, scale = ctx.plan.restore_bundle(path, sha, ctx.trainer, ctx.step)
        models[name] = (bundle["S"], center, scale)


def posterior(plane, stock, ordinal, rank, stats):
    try:
        return ctx.feat.render_posterior(torch, np, ctx.post, plane, stock)
    except ValueError as err:
        if str(err) != "Exact native stock parity":
            raise
    if args.mode == "base":
        patch = json.loads(checked(args.patch, "ce2b27263769278fd9c4b8b41e0f1b036223771119499b83c1d49b20242cf2d7"))
        require((ordinal, rank) == (patch["ordinal"], patch["native_rank"])
                and digest(plane.tobytes()) == patch["source_raw_plane_sha256"]
                and digest(stock.astype(np.uint8).tobytes()) == patch["strict_cuda_logit_sign_tensor_sha256"],
                "Single authorized historical CUDA probability repair")
        ref = patch["native_probability_ref"]
        prob = np.load(io.BytesIO(checked(Path(ref["path"]), ref["sha256"])), allow_pickle=False)
    else:
        require(args.cuda_repair, "A strict-logit CPU/CUDA mismatch requires --cuda-repair")
        with torch.no_grad():
            y = torch.nn.functional.interpolate(torch.from_numpy(plane)[None, None].cuda(),
                        size=(800, 800), mode="bilinear", align_corners=False)[0, 0]
            require(np.array_equal((y > 0).cpu().numpy(), stock), "Original GPU raster")
            prob = y.sigmoid().cpu().numpy()
    stats["cuda_probability_repairs"] += 1
    return prob


def su(record, area, fitted):
    """SU branch of feature_adapter.readouts_sparse, without the other seven controls."""
    small, center, scale = fitted
    q = ctx.step.predict(small, record["features"], center, scale)
    coords = record["coordinates"]
    order = np.arange(len(coords))
    limit = min(8, area // 10, len(coords))
    add = np.lexsort((order, -q[:, 0]))[:limit]
    drop = np.lexsort((order, q[:, 1]))[:limit]
    k = np.count_nonzero(q[add, 0] > q[drop, 1])
    return np.column_stack((coords[add[:k], 0], coords[drop[:k], 1])).reshape(-1)


def apply(stock, flipped, area):
    flat = stock.reshape(-1)
    require(not flat[flipped[::2]].any() and flat[flipped[1::2]].all()
            and np.unique(flipped).size == len(flipped), "Disjoint outside/inside flips")
    edited = flat.copy()
    edited[flipped] ^= True
    rle = codec.encode(np.asfortranarray(edited.reshape(stock.shape), dtype=np.uint8))
    require(codec.area(rle) == area, "Area conservation")
    return dict(size=rle["size"], counts=rle["counts"].decode("ascii"))


def read_image(task):
    ordinal, item, line, stock_line = task
    block = json.loads(line)
    require(block["image_id"] == item["image_id"] and block["native_basename"] == Path(item["member"]).name
            and block["source_prefix"] == block["native_basename"].split("_")[0]
            and block["encoded_sha256"] == item["encoded_sha256"]
            and block["image_content_sha256"] == item["decoded_rgb_sha256"], "Image manifest join")
    raw = archive.read(item["member"])
    require(digest(raw) == item["encoded_sha256"], "DEV image bytes")
    with Image.open(io.BytesIO(raw)) as im:
        rgb = np.asarray(im)
    require(digest(rgb.tobytes()) == item["decoded_rgb_sha256"], "DEV RGB identity")
    imgfeatures = ctx.pair.image_features(rgb)
    pool = ctx.spot.native_candidate_rows(block)
    expected = ctx.rd.stock_block(block["image_id"], pool)
    require(expected == json.loads(stock_line), "Preserved native candidates, scores and masks")
    for c in pool:
        c["area"] = int(codec.area(c["rle"]))
    eligible = [(i, c) for i, c in enumerate(pool) if 32 <= c["area"] < 1024]
    ref = block["logit_capture"]
    path = f"RAW_LOGITS/{ordinal:03d}.npy"
    require(ref["relative_path"] == path, "Logit order")
    data = checked(args.capture / path, ref["sha256"])
    values = np.load(io.BytesIO(data), allow_pickle=False)
    require(values.dtype == np.float32 and list(values.shape) == ref["shape"] == [len(eligible), 144, 144]
            and len(data) == ref["bytes"] and np.isfinite(values).all(), "Original 144x144 planes")
    boxes = ctx.spot.author_boxes(block["raw_boxes_cxcywh"], torch)
    stats = Counter(images=1, mapped=len(pool), eligible=len(eligible))
    edits = {name: {} for name in models}
    for row, ((idx, cand), proof, plane) in enumerate(zip(eligible, ref["candidates"], values, strict=True)):
        q, rank, area = cand["query_id"], cand["rank"], cand["area"]
        require((row, q, rank, area, cand["score"]) == tuple(proof[k] for k in
                ("logit_row", "query_id", "native_rank", "predicted_area", "score")), "Plane identity")
        stock = np.ascontiguousarray(codec.decode(cand["rle"]), dtype=bool)
        prob = posterior(plane, stock, ordinal, rank, stats)
        if not ctx.spot.has_author_support(boxes[q]):
            continue
        record = ctx.feat.extract_candidate(np, ctx.pair, ctx.rank, stock, boxes[q],
                                            cand["score"], prob, imgfeatures)
        if record is None:
            continue
        stats["supported"] += 1
        stats["point_pairs"] += len(record["coordinates"])
        memo = {}
        for name, fitted in models.items():
            flipped = su(record, area, fitted)
            if len(flipped):
                token = tuple(sorted(flipped))
                if token not in memo:
                    memo[token] = apply(stock, flipped, area)
                edits[name][rank] = (flipped.tolist(), memo[token])
                stats[name + "_edited"] += 1
                stats[name + "_swaps"] += len(flipped) // 2
    return dict(stats), edits


def read_dev(a):
    base = a.mode == "base"
    prefix = "base" if base else "frozen"
    heads = {f"{prefix}_{s}": val for s, val in base_refits(a).items()}
    if not base:
        refit = json.loads((a.out / "fit/RESULT_SAFE.json").read_bytes())
        for row in refit["all_initializations"]:
            if row["fold"] is None:
                heads["refit_" + str(row["seed"])] = (a.out / "fit" / HEADS / row["relative_weights"],
                                                         row["weights_sha256"])
        require(len(heads) == 6, "Three frozen and three new FIT heads")
    roster = json.loads(checked(a.root / DEV, "39a40d089d4a54448fe6efca8ea5cc98ad1eb7c0587815f3dd9a3b097173e78f"))
    require(len(roster) == len({r["image_id"] for r in roster}) == 705, "DEV705")
    if base:
        checked(a.capture / QUERIES, "3533d397589a0e615d93ccf92a4bc8f6beea711dfcf08912ec654968c756ed70")
        checked(a.capture / STOCK, "da55f2d3f9bbf08b26d5fae76606b2496a5b482c5fb61f4fab53c23172e5c06e")
        path = a.root / HIST_DEV / "SPARSE_EDITS_PRIVATE.jsonl"
        with path.open("rb") as source:
            h = hashlib.sha256()
            for raw in iter(lambda: source.read(1024**2), b""):
                h.update(raw)
            require(h.hexdigest() == "f8c20ce94715e651a1e5cd90e2213a3a2793c2b9454de45de212d07c69335a6b",
                    "Original sparse edits")
    stats = Counter()
    started = time.monotonic()
    with ExitStack() as stack:
        if base:
            original = stack.enter_context(path.open("rb"))
        streams = {}
        for name in heads:
            folder = a.out / name
            folder.mkdir(exist_ok=True)
            require(not (folder / STOCK).exists(), "Output exists")
            streams[name] = stack.enter_context((folder / (STOCK + ".part")).open("wb"))
        with (a.capture / QUERIES).open("rb") as q, (a.capture / STOCK).open("rb") as s:
            tasks = [(i, *row) for i, row in enumerate(zip(roster, q, s, strict=True), 1)]
        with ProcessPoolExecutor(a.workers, initializer=initialize, initargs=(a, heads)) as pool:
            results = pool.map(read_image, tasks)
            for (i, item, _, stock_line), (counts, by_name) in zip(tasks, results, strict=True):
                stats.update(counts)
                stock = json.loads(stock_line)
                if base:
                    old = json.loads(next(original))
                    require((i, item["image_id"]) == (old["ordinal"], old["image_id"]), "Old image key")
                for name, edits in by_name.items():
                    if base:
                        rows = old["seeds"][name.split("_")[1]]
                        expected = {int(k): v["SU"]["flipped"] for k, v in rows.items() if "SU" in v}
                        require({k: v[0] for k, v in edits.items()} == expected, f"Historical SU {i}/{name}")
                    coco = [dict(c, segmentation=edits[rank][1]) if rank in edits else c
                            for rank, c in zip(stock["native_ranks"], stock["coco"], strict=True)]
                    streams[name].write(encode(dict(stock, coco=coco)))
                if i % 50 == 0 or i in (1, 705):
                    print(i, dict(stats), round(time.monotonic()-started, 2), flush=True)
        if base:
            require(not original.read(1) and stats["mapped"] == 67386 and stats["eligible"] == 42325
                    and stats["cuda_probability_repairs"] == 1, "Full base readout")
    summary = dict(mode=a.mode, seconds=time.monotonic()-started, counts=dict(stats), heads={},
                   all_18_base_bundles_exact=True, original_3_seed_SU_exact=True if base else None)
    for name, (_, sha) in heads.items():
        out = a.out / name / STOCK
        out.with_name(STOCK + ".part").rename(out)
        summary["heads"][name] = dict(bundle_sha256=sha, predictions_sha256=digest(out.read_bytes()))
    (a.out / (a.mode + "_summary.json")).write_bytes(encode(summary))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("base-fit", "base", "fit", "dev"), required=True)
    for key in ("root", "out", "capture"):
        p.add_argument("--" + key, required=True, type=Path)
    for key in ("archive", "patch", "code", "shapely-site"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--workers", default=6, type=int)
    p.add_argument("--cuda-repair", action="store_true", help="Rerender only CPU/CUDA sign disagreements")
    a = p.parse_args()
    if a.workers < 1:
        p.error("--workers must be positive")
    if a.mode in ("fit", "base-fit") and a.shapely_site is None:
        p.error("--shapely-site is required for FIT runs")
    if a.mode in ("base", "dev") and a.archive is None:
        p.error("--archive is required for DEV runs")
    if a.mode == "base" and a.patch is None:
        p.error("--patch is required for the original DEV replay")
    if a.code is None:
        a.code = a.root / "github_release_20261011/research_round_20260925_global/code"
    if a.mode == "base-fit":
        nora_fit.run_base(a, a.root / COHORT, a.root / FIT_DIR)
    elif a.mode == "fit":
        nora_fit.run_fit(a, a.root / COHORT, a.root / FIT_DIR, load_code, checked)
    else:
        read_dev(a)


if __name__ == "__main__":
    main()
