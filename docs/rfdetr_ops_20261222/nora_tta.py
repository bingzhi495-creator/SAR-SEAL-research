"""Read fused TTA candidates, then apply the fixed DEV705 NORA transfer rules.

Candidate identifiers are zero-based positions in each image's fused list.
They have no correspondence to original RF-DETR queries or single-view ranks.
The original three FIT109 calibrations, label-free features and edit rules
are reused. No joint detector slots or missing detections are reconstructed.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nora_points as points
from nora_points import nora, np, torch, codec, Image, require, checked, digest, encode


def fused_candidates(row, stock, max_candidates):
    ids, ranks = row["native_ids"], row["native_ranks"]
    scores, rles, boxes = row["ship_scores"], row["all_rles"], row["raw_boxes_cxcywh"]
    n = len(ids)
    require(n <= max_candidates and ids == list(range(n)) and ranks == list(range(1, n + 1))
            and len(scores) == len(rles) == len(boxes) == n, "Fused list dimensions and ordering")
    require(all(0 <= s <= 1 for s in scores) and all(s >= t for s, t in zip(scores, scores[1:])),
            "Finite descending fused confidences")
    require(row["image_id"] == stock["image_id"] and ranks == stock["native_ranks"]
            and len(stock["coco"]) == n, "Fused image and candidate identities")
    eligible = []
    for j, det in enumerate(stock["coco"]):
        require(det["image_id"] == row["image_id"] and det["category_id"] == 1
                and det["score"] == scores[j] and det["segmentation"] == rles[j]
                and rles[j]["size"] == [800, 800], "Fused COCO score and segmentation")
        size = int(codec.area(rles[j]))
        if 32 <= size < 1024:
            eligible.append((j, ranks[j], scores[j], size, rles[j]))
    # Same normalized cxcywh to clipped pixel xyxy conversion as the original
    # readout, generalized to the actual number of fused boxes (including 0).
    x = torch.as_tensor(boxes, dtype=torch.float32) if n else torch.empty((0, 4), dtype=torch.float32)
    require(tuple(x.shape) == (n, 4) and bool(torch.isfinite(x).all())
            and bool((x[:, 2:] >= 0).all()), "Fused cxcywh boxes")
    center, half = x[:, :2], x[:, 2:]*.5
    xyxy = (torch.cat((center - half, center + half), dim=1)*800).clamp(0, 800).numpy()
    return n, eligible, xyxy


def prepare(task):
    a = nora.args
    ctx = points.ctx
    i, item, query, stock_line = task
    row, stock = json.loads(query), json.loads(stock_line)
    require(row["image_id"] == item["image_id"] and row["native_basename"] == Path(item["member"]).name
            and row["encoded_sha256"] == item["encoded_sha256"]
            and row["image_content_sha256"] == item["decoded_rgb_sha256"], "Original image identity")
    n, eligible, boxes = fused_candidates(row, stock, a.max_candidates)
    ref = row.get("logit_capture")
    if not eligible and ref is None:
        logits, proofs = (), ()
    else:
        path = f"RAW_LOGITS/{i:03d}.npy"
        require(ref["relative_path"] == path, "Original sidecar order")
        raw = checked(a.capture / path, ref["sha256"])
        logits = np.load(BytesIO(raw), allow_pickle=False)
        proofs = ref["candidates"]
        require(len(raw) == ref["bytes"] and logits.dtype == np.float32 and np.isfinite(logits).all()
                and list(logits.shape) == ref["shape"] == [len(eligible), 144, 144], "Fused logit planes")
    if eligible:
        data = points.archive.read(item["member"])
        require(digest(data) == item["encoded_sha256"], "Encoded image")
        with Image.open(BytesIO(data)) as im:
            rgb = np.asarray(im)
        require(digest(rgb.tobytes()) == item["decoded_rgb_sha256"], "Decoded image")
        features = ctx.pair.image_features(rgb)
    stats = Counter(images=1, mapped=n, eligible=len(eligible), empty_images=int(n == 0))
    ranks, endpoints, probs, offsets = [], [], [], [0]
    for j, ((idx, rank, score, area, rle), proof, plane) in enumerate(
            zip(eligible, proofs, logits, strict=True)):
        require((j, idx, rank, area, score) == tuple(proof[k] for k in
                ("logit_row", "query_id", "native_rank", "predicted_area", "score")), "Fused logit mapping")
        mask = np.ascontiguousarray(codec.decode(rle), dtype=bool)
        posterior = nora.posterior(plane, mask, i, rank, stats)
        if not ctx.spot.has_author_support(boxes[idx]):
            continue
        rec = ctx.feat.extract_candidate(np, ctx.pair, ctx.rank, mask, boxes[idx], score, posterior, features)
        if rec is None:
            continue
        coords = rec["coordinates"]
        require(0 < len(coords) <= 32 and np.unique(coords).size == coords.size
                and not mask.reshape(-1)[coords[:, 0]].any() and mask.reshape(-1)[coords[:, 1]].all(),
                "Disjoint outside and inside support")
        pred = np.stack([ctx.step.predict(bundle[k], rec["features"], center, scale)
                         for k in ("S", "L") for bundle, center, scale in points.models], axis=1)
        ranks.append(rank)
        endpoints.append(coords)
        probs.append(pred)
        offsets.append(offsets[-1] + len(coords))
    dest = a.folder / "points" / f"{i:03d}.npz"
    np.savez(dest, image_id=row["image_id"], ranks=np.array(ranks, dtype=np.int16), offsets=offsets,
             coords=np.vstack(endpoints) if endpoints else np.empty((0, 2), np.int32),
             probs=np.vstack(probs) if probs else np.empty((0, 6, 2), np.float32))
    stats.update(supported=len(ranks), point_pairs=offsets[-1])
    return dict(stats), digest(dest.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "old", "capture", "folder"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--max-candidates", type=int, choices=(24, 40), default=40)
    p.add_argument("--cuda-repair", action="store_true")
    a = p.parse_args()
    require(a.workers > 0, "Positive worker count")
    a.code = a.root / "github_release_20261011/research_round_20260925_global/code"
    a.mode = "dev"
    heads = nora.base_refits(SimpleNamespace(root=a.root, out=a.old/"5202/nora"))
    manifest = json.loads(checked(a.root/nora.DEV, "39a40d089d4a54448fe6efca8ea5cc98ad1eb7c0587815f3dd9a3b097173e78f"))
    require(len(manifest) == len({r["image_id"] for r in manifest}) == 705, "Fixed DEV705 population")
    queries = (a.capture/nora.QUERIES).read_bytes()
    fused = (a.capture/nora.STOCK).read_bytes()
    tasks = [(i, *r) for i, r in enumerate(zip(manifest, queries.splitlines(), fused.splitlines(), strict=True), 1)]
    a.folder.mkdir(parents=True, exist_ok=False)
    (a.folder/"points").mkdir()
    (a.folder/nora.STOCK).write_bytes(fused)
    started = time.monotonic()
    counts, hashes = Counter(), []
    with ProcessPoolExecutor(a.workers, initializer=points.init, initargs=(a, heads)) as pool:
        for i, (stats, h) in enumerate(pool.map(prepare, tasks), 1):
            counts.update(stats)
            hashes.append(h)
            if i in (1, 705) or i % 100 == 0:
                print(i, dict(counts), time.monotonic()-started, flush=True)
    report = dict(seconds=time.monotonic()-started, counts=dict(counts), original=False,
                  candidate_identity="fused_list_position", max_candidates=a.max_candidates,
                  query_sha256=digest(queries), stock_sha256=digest(fused), point_sha256=hashes,
                  heads={str(seed): row[1] for seed, row in heads.items()})
    (a.folder/"points.json").write_bytes(encode(report))

    def run(stage, extra):
        subprocess.run([sys.executable, "-I", "-B", "-X", "utf8",
                        str(Path(__file__).with_name(stage+".py")), "--workers", str(a.workers),
                        "--folder", str(a.folder), *extra], check=True)

    run("nora_grid", ["--old", str(a.old), "--names", "raw", "su5217", "su5218", "su5219",
                      "mean8", "meanF", "free45"])
    run("nora_score", ["--root", str(a.root)])


if __name__ == "__main__":
    main()
