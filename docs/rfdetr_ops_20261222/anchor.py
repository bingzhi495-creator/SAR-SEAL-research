"""Frozen last-head multiview fusion at fixed native ranks and scores.

Read only completed view and last-head prediction archives. Matching uses
inverse-transformed boxes and positive 144-grid logits, without labels.
The first mapped 24 ship slots may be edited. Every unpaired slot and the
entire remaining native tail retain their original RLE. No rescoring.
"""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"rfdetr_geofield_20261221/real"))
from engine import codec, encode, np, raster, sha, STOCK, torch

QUERIES = "QUERIES_PRIVATE.jsonl"
VIEWS = ("id", "h", "v", "hv", "t", "th", "tv", "thv")
# Minimum box IoU, mask IoU, relative donor score, retained anchor weight.
RULES = {"": (.45, .40, .25, .45), "tight": (.65, .60, .50, .65),
         "loose": (.35, .25, .10, .35)}
POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint8)


def read_view(path, i, iid):
    with np.load(path/f"{i:03}.npz", allow_pickle=False) as data:
        assert int(data["image_id"]) == iid
        values = data["masks"][1]
        sc, box = data["scores"], data["boxes"]
        assert values.shape == (len(sc), 144, 144) and len(sc) <= 24
        assert values.dtype == np.float16 and np.isfinite(box).all() and np.isfinite(sc).all()
        return sc, box, values, data["keys"], data["ranks"]


def pair_edges(anchor, views):
    """Preselect overlapping boxes, then calculate binary mask IoU exactly."""
    scores, boxes, logits = anchor
    donor_scores = np.concatenate([v[0] for v in views])
    donor_boxes = np.concatenate([v[1] for v in views])
    donor_masks = np.concatenate([v[2] for v in views])
    group = np.repeat(np.arange(1, len(views)+1), [len(v[0]) for v in views])
    def extent(b):
        return b[..., :2]-.5*b[..., 2:], b[..., :2]+.5*b[..., 2:], b[..., 2:].prod(-1)
    a0, a1, aa = extent(boxes[:,None])
    b0, b1, ab = extent(donor_boxes)
    inter = (np.minimum(a1,b1)-np.maximum(a0,b0)).clip(0).prod(-1)
    biou = inter / np.maximum(aa+ab-inter, 1.e-10)
    ii, jj = np.nonzero(biou >= min(r[0] for r in RULES.values()))
    # Finite binary16 has the same strict sign test as its signed bit pattern.
    # Pack before gathering pairs so memory scales with the number of edges.
    binary = donor_masks.view(np.int16) > 0
    a = np.packbits((logits>0).reshape(len(logits),-1), axis=-1)
    b = np.packbits(binary.reshape(len(binary),-1), axis=-1)
    area_a, area_b = POPCOUNT[a].sum(1), POPCOUNT[b].sum(1)
    ov = POPCOUNT[a[ii] & b[jj]].sum(1)
    miou = ov / np.maximum(1, area_a[ii]+area_b[jj]-ov)
    biou = biou[ii,jj]
    product = miou * biou
    quality = product * np.sqrt(scores[ii] * donor_scores[jj])
    order = np.argsort(-quality, kind="stable")
    return ii[order], jj[order], group, donor_scores, donor_masks, biou[order], miou[order]


def combine(anchor, edges, rule, counts):
    """Greedy one-to-one assignment per view. Keep at most one donor per view."""
    scores, _, native = anchor
    ii, jj, group, sc, masks, box, mask = edges
    bmin, mmin, rel, weight = RULES[rule]
    valid = (box >= bmin) & (mask >= mmin) & (sc[jj] >= rel*scores[ii])
    used, paired = set(), set()
    rows = [[] for _ in range(len(scores))]
    for k in np.flatnonzero(valid):
        i, j = int(ii[k]), int(jj[k])
        key = (i, group[j])
        if j in used or key in paired:
            continue
        used.add(j)
        paired.add(key)
        rows[i].append((int(group[j]), j, float(sc[j]*box[k]*mask[k])))
    result = {n: {} for n in counts}
    for i, row in enumerate(rows):
        if not row:
            continue
        row.sort()
        ix = [t[1] for t in row]
        donors = masks[ix].astype(np.float32)
        ws = np.asarray([t[2] for t in row], dtype=np.float32)
        assert (ws>0).all() and np.isfinite(donors).all()
        sizes = np.searchsorted([t[0] for t in row], counts)
        for n, size in zip(counts, sizes):
            if size:
                alt = np.einsum("n,nhw->hw", ws[:size]/ws[:size].sum(), donors[:size])
                result[n][i] = weight*native[i] + (1-weight)*alt
    return result


def read_native(folder, q, stock, view):
    ids = q["native_ids"]
    assert len(ids) == len(stock["coco"]) == len(set(ids))
    assert q["native_ranks"] == stock["native_ranks"]
    for k, det in zip(ids, stock["coco"]):
        assert q["all_rles"][k] == det["segmentation"] and q["ship_scores"][k] == det["score"]
    scores, boxes, values, keys, ranks = view
    n = min(24, len(ids))
    assert keys.tolist() == ids[:n] and ranks.tolist() == q["native_ranks"][:n]
    assert scores.tolist() == [q["ship_scores"][k] for k in ids[:n]]
    assert boxes.tolist() == [q["raw_boxes_cxcywh"][k] for k in ids[:n]]
    ref = q["logit_capture"]
    data = (folder/ref["relative_path"]).read_bytes()
    assert sha(data) == ref["sha256"]
    fp = np.load(BytesIO(data), allow_pickle=False)
    assert fp.dtype == np.float32 and list(fp.shape) == ref["shape"]
    orig = {int(r["query_id"]): fp[r["logit_row"]] for r in ref["candidates"]}
    planes = values.astype(np.float32)
    for i, k in enumerate(ids[:n]):
        if k in orig:
            assert np.array_equal(orig[k].astype(np.float16), values[i])
            planes[i] = orig[k]
    return (scores, boxes, planes), orig


def write(dest, i, q, stock, planes, rles, orig, capture, stats):
    ids, ranks = q["native_ids"], q["native_ranks"]
    preds = list(stock["coco"])
    all_rles = list(q["all_rles"])
    assert len(rles) == len(planes)
    for j, rle in zip(planes, rles):
        assert j < 24
        stats["mask_changes"] += int(preds[j]["segmentation"] != rle)
        stats["anchor_fp32"] += int(ids[j] in orig)
        preds[j] = dict(preds[j], segmentation=rle)
        all_rles[ids[j]] = rle
    with (dest/STOCK).open("ab") as f:
        f.write(encode(dict(stock, coco=preds)))
    stats["fused"] += len(planes)
    stats["native"] += len(preds)
    if not capture:
        return
    area = codec.area([all_rles[k] for k in ids])
    keep = np.flatnonzero((area >= 32) & (area < 1024)).tolist()
    target = np.empty((len(keep), 144, 144), dtype=np.float32)
    descriptors = []
    for row, j in enumerate(keep):
        k = ids[j]
        target[row] = planes[j] if j in planes else orig[k]
        stats["unchanged_plane_copies"] += int(j not in planes)
        descriptors.append(dict(logit_row=row, query_id=k, native_rank=ranks[j],
                                score=preds[j]["score"], predicted_area=int(area[j])))
    filename = f"RAW_LOGITS/{i:03}.npy"
    buf = BytesIO()
    np.save(buf, target, allow_pickle=False)
    raw = buf.getvalue()
    (dest/filename).write_bytes(raw)
    ref = dict(relative_path=filename, sha256=sha(raw), bytes=len(raw), shape=list(target.shape),
               candidates=descriptors)
    with (dest/QUERIES).open("ab") as f:
        f.write(encode(dict(q, all_rles=all_rles, logit_capture=ref)))
    stats["eligible"] += len(keep)


@torch.no_grad()
def run(work, seed):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1., 1.4*2**30/torch.cuda.mem_get_info()[1]))
    t = perf_counter()
    seeds = [5202, 5203] if seed == 5202 else [5203]
    views = [work/str(s)/"views"/name for s in seeds for name in VIEWS]
    for path in views:
        meta = json.loads((path/"view.json").read_bytes())
        assert meta["images"] == 705 and meta["top"] == 24
        assert meta["view"] == path.name and meta["seed"] == int(path.parents[1].name)
    base = work/str(seed)/"dev/last"
    closed = json.loads((base/"closed.json").read_bytes())
    assert closed["seed"] == seed and closed["images"] == 705
    assert closed["last_stock_exact"] == sha((base/STOCK).read_bytes())
    out = work/"anchor"/str(seed)
    counts = [2,4,8,16] if seed == 5202 else [2,4,8]
    tags = {f"a{n}{r}": (n,r) for r in RULES for n in counts if n >= 8 or not r}
    captures = [k for k in tags if k in ("a8","a16")]
    stats = {k:Counter() for k in tags}
    out.mkdir(parents=True, exist_ok=False)
    for k in tags:
        (out/k).mkdir()
        if k in captures:
            (out/k/"RAW_LOGITS").mkdir()
    with (base/QUERIES).open("rb") as f, (base/STOCK).open("rb") as g:
        for i,(line,raw) in enumerate(zip(f,g,strict=True),1):
            q, stock = json.loads(line), json.loads(raw)
            iid = q["image_id"]
            assert stock["image_id"] == iid
            inputs = [read_view(v,i,iid) for v in views]
            native, orig = read_native(base, q, stock, inputs[0])
            edges = pair_edges(native, inputs[1:])
            ops = {}
            for rule in RULES:
                nn = [v for v,r in tags.values() if r == rule]
                for n,planes in combine(native, edges, rule, nn).items():
                    ops[f"a{n}{rule}"] = planes
            # Rasterize only edited masks, using the same CUDA interpolation as engine.emit.
            flat = [p for arm in ops.values() for p in arm.values()]
            encoded = []
            for start in range(0, len(flat), 48):
                x = torch.from_numpy(np.stack(flat[start:start+48])).cuda()
                encoded.extend(raster(x,(800,800)))
            pos = 0
            for k,planes in ops.items():
                end = pos + len(planes)
                write(out/k,i,q,stock,planes,encoded[pos:end],orig,k in captures,stats[k])
                pos = end
            assert pos == len(encoded)
            if i in (1,10,30) or i%100 == 0:
                print(seed,i,round(perf_counter()-t,2),flush=True)
    assert i == 705
    for k in tags:
        assert stats[k]["native"] == closed["mapped"]
        stats[k]["stock_sha256"] = sha((out/k/STOCK).read_bytes())
        if k in captures:
            stats[k]["queries_sha256"] = sha((out/k/QUERIES).read_bytes())
    report = dict(seed=seed, images=i, native_stock_sha256=closed["last_stock_exact"],
                  seconds=perf_counter()-t, cuda_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  rules=RULES, tags=tags, capture=captures, counts=stats)
    (out/"anchor.json").write_bytes(encode(report))
    print(report,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(5202,5203),required=True)
    args = p.parse_args()
    run(args.work, args.seed)
