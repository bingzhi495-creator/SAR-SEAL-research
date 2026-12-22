"""Additional score-only diagnostics using fixed, transformed-view native outputs.

Use the raw top-24 last-block masks at 144x144 for agreement and threshold
stability. No transformed view supplies a candidate or changes a binary mask.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank as r
from rank import np, m, mask, json
from scipy.special import expit

VIEWS = ("id", "h", "v", "hv", "t", "th", "tv", "thv")


def load(folder, view, i):
    with np.load(folder/view/f"{i:03}.npz", allow_pickle=False) as z:
        x = z["masks"][1].astype(np.float32)
        ids, s, ranks = int(z["image_id"]), z["scores"].astype(float), z["ranks"]
        m.require(len(s) == len(ranks) == len(x) and np.isfinite(x).all(), "Invalid view")
        binary = np.asfortranarray((x > 0).transpose(1, 2, 0), dtype=np.uint8)
        return ids, s, ranks, x, mask.encode(binary)


def features(folder, i, rows):
    iid, s, ranks, x, rles = load(folder, "id", i)
    keys = [(iid, int(j)) for j in ranks]
    m.require(all(rows[k]["score"] == score for k, score in zip(keys, s)), "Score mismatch")
    inside = x > 0
    confidence = (expit(x) * inside).sum((1, 2)) / np.maximum(1, inside.sum((1, 2)))
    stability = (x > 1).sum((1, 2)) / np.maximum(1, (x > -1).sum((1, 2)))
    votes = []
    for view in VIEWS[1:]:
        other_iid, probs, _, _, others = load(folder, view, i)
        m.require(iid == other_iid, "Misaligned image")
        ov = np.asarray(mask.iou(rles, others, [0]*len(others)))
        # Choose each candidate's best counterpart independently. A low-overlap
        # match cannot lend confidence to another ship.
        j = np.argmax(ov * np.sqrt(probs), axis=1)
        iou = ov[np.arange(len(j)), j]
        support = np.where(iou >= .3, probs[j], 0.)
        votes.append(np.stack([support, iou, iou*support], axis=1))
    agreement = np.mean(votes, axis=0)
    return keys, np.column_stack([confidence, stability, agreement])


def capture(task):
    root, work, seed = task
    folder = work/seed/"views"
    reports = [json.loads((folder/view/"view.json").read_bytes()) for view in VIEWS]
    m.require(all(a["images"] == 705 and a["top"] == 24 and str(a["seed"]) == seed
                  and a["view"] == v for a, v in zip(reports, VIEWS)), "Incomplete or different views")
    manifest = json.loads((root/m.DEV/"DEV_IMAGE_ONLY_MANIFEST_PRIVATE.json").read_bytes())
    rows, digest = m.predictions(work/seed/"dev/last", {a["image_id"]: [800, 800] for a in manifest})
    m.require(digest == reports[0]["last_stock_exact"], "Raw stream mismatch")
    keys, stats = [], []
    for i in range(1, 706):
        k, x = features(folder, i, rows)
        keys.extend(k)
        stats.append(x)
        if i % 150 == 0:
            print(seed, i, flush=True)
    m.require(len(set(keys)) == len(keys), "Duplicate candidate")
    np.savez(work/"rank"/(seed+"_PRIVATE.npz"), keys=np.array(keys), features=np.vstack(stats),
             stock_sha256=digest)


def blend(rows, keys, factor):
    out = dict(rows)
    for key, f in zip(keys, factor):
        out[key] = dict(rows[key], score=float(rows[key]["score"]*f))
    return out


def evaluate(task):
    root, work, fit, seed, arm = task
    if arm == "raw":
        path = work/seed/"dev/last"
    else:
        path = work/"nora"/(seed+"_last")/arm
    gt, _ = m.ground_truth(root, "dev")
    imgs = {i["id"]: [800, 800] for i in gt["images"]}
    rows, digest = m.predictions(path, imgs)
    original, stock = m.predictions(work/seed/"dev/last", imgs)
    m.require(rows.keys() == original.keys() and
              all(rows[k]["score"] == original[k]["score"] for k in rows), "Native rank mismatch")
    cache = work/"rank"/(seed+"_PRIVATE.npz")
    with np.load(cache, allow_pickle=False) as z:
        m.require(str(z["stock_sha256"]) == stock, "Wrong view cache")
        keys = [tuple(key) for key in z["keys"]]
        confidence, stability, votes, iou, quality = z["features"].T
    models, _ = r.fit(root, fit, select=False)
    train = json.loads((work/"rank/fit.json").read_bytes())
    m.require(train["selected"] == "context" and train["arms"]["context"]["alpha"] == .3,
              "Wrong SCIC variant")
    kk, xx, _ = r.extract(rows)
    context = r.rescored(rows, kk, models["context"].predict(xx), .3)
    scores = {"native": m.coco_score(gt, rows)[0], "context": m.coco_score(gt, context)[0]}
    # The +1 term limits the penalty when the top-24 cache misses a counterpart.
    for name, x in [("fg", confidence), ("stability", stability), ("vote", votes),
                    ("iou", iou), ("vote_iou", quality)]:
        scores[name] = m.coco_score(gt, blend(rows, keys, (.5+.5*x)))[0]
    for name, x in [("vote", votes), ("iou", iou), ("vote_iou", quality)]:
        scores["context_"+name] = m.coco_score(gt, blend(context, keys, (.5+.5*x)))[0]
    print(seed, arm, {k: (round(v["AP"], 4), round(v["AP75"], 4)) for k, v in scores.items()}, flush=True)
    return seed+"_"+arm, dict(candidates=len(rows), top24=len(keys), predictions_sha256=digest, coco=scores)


def main():
    p = r.argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "fit"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--seeds", nargs="+", default=["5202", "5203"])
    p.add_argument("--arms", nargs="+", default=["raw", "mean8"])
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with ProcessPoolExecutor(4) as pool:
        if not args.reuse:
            list(pool.map(capture, [(args.root, args.work, seed) for seed in args.seeds]))
        jobs = [(args.root, args.work, args.fit, seed, arm) for seed in args.seeds for arm in args.arms]
        results = dict(pool.map(evaluate, jobs))
    r.write(args.out, dict(split="DEV705", gt=1782, heads="last", views=VIEWS, gt_sha256=m.DEV_SHA,
                           rules=["Exploratory fixed-candidate score diagnostics on 144-grid masks.",
                                  "Top 24 multiplied by (1+x)/2. Others retain their reference scores.",
                                  "fg is foreground mean probability, stability uses logits above +1 and -1.",
                                  "vote, iou and vote_iou average corresponding quantities over seven other views.",
                                  "context variants apply the multiplier after FIT109 reranking."], results=results))


if __name__ == "__main__":
    main()
