"""Compute immutable per-candidate ROH probabilities for a closed DEV705 carrier.

Use the three original 5202 FIT109 S/L bundles. No DEV label input.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rfdetr_geofield_20261221/real"))
import nora
from nora import np, torch, codec, Image, require, checked, digest, encode


def init(args, heads):
    global ctx, archive, models
    ctx = nora.load_code(args)
    nora.ctx = ctx
    nora.args = args
    archive = ZipFile(args.archive)
    models = []
    for seed in nora.SEEDS:
        bundle, center, scale = ctx.plan.restore_bundle(*heads[seed], ctx.trainer, ctx.step)
        models.append((bundle, center, scale))


def prepare(task):
    a = nora.args
    i, item, query, stock_line = task
    block = json.loads(query)
    require(block["image_id"] == item["image_id"]
            and block["native_basename"] == Path(item["member"]).name
            and block["encoded_sha256"] == item["encoded_sha256"]
            and block["image_content_sha256"] == item["decoded_rgb_sha256"], "Image identity")
    data = archive.read(item["member"])
    require(digest(data) == item["encoded_sha256"], "Encoded image")
    with Image.open(BytesIO(data)) as im:
        rgb = np.asarray(im)
    require(digest(rgb.tobytes()) == item["decoded_rgb_sha256"], "Decoded image")
    features = ctx.pair.image_features(rgb)
    pool = ctx.spot.native_candidate_rows(block)
    stock = json.loads(stock_line)
    expected = ctx.rd.stock_block(block["image_id"], pool)
    require(all(stock[k] == expected[k] for k in ("image_id", "native_ranks", "coco")),
            "Native candidate, score and mask order")
    area = codec.area([c["rle"] for c in pool])
    eligible = [(c, int(size)) for c, size in zip(pool, area, strict=True) if 32 <= size < 1024]
    ref = block["logit_capture"]
    path = f"RAW_LOGITS/{i:03d}.npy"
    require(ref["relative_path"] == path, "Logit order")
    raw = checked(a.capture/path, ref["sha256"])
    logits = np.load(BytesIO(raw), allow_pickle=False)
    require(len(raw) == ref["bytes"] and logits.dtype == np.float32 and np.isfinite(logits).all()
            and list(logits.shape) == ref["shape"] == [len(eligible), 144, 144], "144x144 planes")
    boxes = ctx.spot.author_boxes(block["raw_boxes_cxcywh"], torch)
    stats = Counter(images=1, mapped=len(pool), eligible=len(eligible))
    ranks, points, posterior, offsets = [], [], [], [0]
    for j, ((c, size), proof, plane) in enumerate(zip(eligible, ref["candidates"], logits, strict=True)):
        q, rank = c["query_id"], c["rank"]
        require((j, q, rank, size, c["score"]) == tuple(proof[k] for k in
                ("logit_row", "query_id", "native_rank", "predicted_area", "score")), "Logit mapping")
        mask = np.ascontiguousarray(codec.decode(c["rle"]), dtype=bool)
        prob = nora.posterior(plane, mask, i, rank, stats)
        if not ctx.spot.has_author_support(boxes[q]):
            continue
        rec = ctx.feat.extract_candidate(np, ctx.pair, ctx.rank, mask, boxes[q], c["score"], prob, features)
        if rec is None:
            continue
        coords = rec["coordinates"]
        require(np.unique(coords).size == coords.size and 0 < len(coords) <= 32
                and not mask.reshape(-1)[coords[:, 0]].any() and mask.reshape(-1)[coords[:, 1]].all(),
                "Original disjoint add and drop pools")
        pred = np.stack([ctx.step.predict(bundle[k], rec["features"], center, scale)
                         for k in ("S", "L") for bundle, center, scale in models], axis=1)
        ranks.append(rank)
        points.append(coords)
        posterior.append(pred)
        offsets.append(offsets[-1] + len(coords))
    dest = a.out / "points" / f"{i:03d}.npz"
    np.savez(dest, image_id=block["image_id"], ranks=np.array(ranks, dtype=np.int16), offsets=offsets,
             coords=np.vstack(points) if points else np.empty((0, 2), np.int32),
             probs=np.vstack(posterior) if posterior else np.empty((0, 6, 2), np.float32))
    stats.update(supported=len(ranks), point_pairs=offsets[-1])
    return dict(stats), digest(dest.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out", "capture", "archive", "old"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--patch", type=Path, help="Only for the original 5202 base capture")
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--cuda-repair", action="store_true")
    a = p.parse_args()
    a.code = a.root / "github_release_20261011/research_round_20260925_global/code"
    a.mode = "base" if a.patch else "dev"
    heads = nora.base_refits(SimpleNamespace(root=a.root, out=a.old/"5202/nora"))
    manifest = json.loads(checked(a.root/nora.DEV, "39a40d089d4a54448fe6efca8ea5cc98ad1eb7c0587815f3dd9a3b097173e78f"))
    require(len(manifest) == len({r["image_id"] for r in manifest}) == 705, "Fixed DEV705 images")
    queries = (a.capture/nora.QUERIES).read_bytes()
    native = (a.capture/nora.STOCK).read_bytes()
    if a.patch:
        require(digest(queries) == "3533d397589a0e615d93ccf92a4bc8f6beea711dfcf08912ec654968c756ed70"
                and digest(native) == "da55f2d3f9bbf08b26d5fae76606b2496a5b482c5fb61f4fab53c23172e5c06e",
                "Original 5202 base capture")
    tasks = [(i, *r) for i, r in enumerate(zip(manifest, queries.splitlines(), native.splitlines(), strict=True), 1)]
    (a.out/"points").mkdir(parents=True)
    (a.out/nora.STOCK).write_bytes(native)
    started = time.monotonic()
    counts, hashes = Counter(), []
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a, heads)) as pool:
        for i, (stats, h) in enumerate(pool.map(prepare, tasks), 1):
            counts.update(stats)
            hashes.append(h)
            if i in (1, 705) or i % 100 == 0:
                print(i, dict(counts), time.monotonic() - started, flush=True)
    if a.patch:
        require(counts["supported"] == 40897 and counts["cuda_probability_repairs"] == 1, "Original support")
    report = dict(seconds=time.monotonic()-started, counts=dict(counts), original=bool(a.patch),
                  query_sha256=digest(queries), stock_sha256=digest(native), point_sha256=hashes,
                  heads={str(seed): row[1] for seed, row in heads.items()})
    (a.out/"points.json").write_bytes(encode(report))


if __name__ == "__main__":
    main()
