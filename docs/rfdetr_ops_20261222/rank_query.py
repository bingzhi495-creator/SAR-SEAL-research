"""Additional controls using frozen RF-DETR output boxes and candidate logits.

Same FIT109 supervision and alpha as the context branch. Use base FIT109
queries for learning and corresponding last-block queries for DEV705 scoring.
Scores are estimated on unedited predictions and then held for NORA transfer.
"""
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank as r
from rank import np, json, m, mask, sha256
from scipy.special import expit

BOX = ["bbox_iou", "box_fill", "rel_x", "rel_y", "width_ratio", "height_ratio",
       "box_short", "box_long", "box_margin", "other_class_logit"]
POST = ["logit_peak", "fg_mean", "fg_std", "stability", "soft_iou", "soft_edge_mass"]
BRANCHES = dict(context=len(r.FEATURES), box=len(r.FEATURES)+len(BOX),
                box_post=len(r.FEATURES)+len(BOX)+len(POST))
ALPHA = .3


def query_features(folder, rows, keys):
    feats = {}
    inp = (folder/"QUERIES_PRIVATE.jsonl").read_bytes()
    eligible = set(keys)
    for line in inp.splitlines():
        q = json.loads(line)
        iid, data = q["image_id"], q["logit_capture"]
        file = folder/data["relative_path"]
        content = file.read_bytes()
        m.require(sha256(content).hexdigest() == data["sha256"], "Logit file mismatch")
        x = np.load(BytesIO(content), allow_pickle=False)
        indices = {v["query_id"]: v["logit_row"] for v in data["candidates"]}
        for query, rank in zip(q["native_ids"], q["native_ranks"]):
            key = iid, rank
            if key not in eligible:
                continue
            det = rows[key]
            seg = det["segmentation"]
            m.require(det["score"] == q["ship_scores"][query] and seg == q["all_rles"][query],
                      "Unaligned query")
            cx, cy, w, h = 800*np.array(q["raw_boxes_cxcywh"][query])
            left, top, mw, mh = mask.toBbox(seg)
            l, t, u, b = cx-w/2, cy-h/2, cx+w/2, cy+h/2
            a = max(0, min(left+mw, u)-max(left, l))*max(0, min(top+mh, b)-max(top, t))
            p = int(mask.area(seg))
            box = [a/max(1, mw*mh+w*h-a), p/max(1, w*h),
                   abs(left+mw/2-cx)/max(1, w), abs(top+mh/2-cy)/max(1, h),
                   mw/max(1, w), mh/max(1, h), min(w, h), max(w, h),
                   min(l, t, 800-u, 800-b), q["raw_classifier_logits"][query][1]]
            # Only the original NORA support has stored 144-grid logits.
            m.require((32 <= p < 1024) == (query in indices), "Logit support mismatch")
            post = [np.nan]*len(POST)
            if query in indices:
                f = x[indices[query]]
                prob = expit(f)
                inside = f > 0
                pos = prob[inside]
                support = max(1, len(pos))
                post = [f.max(), pos.mean() if len(pos) else 0., pos.std() if len(pos) else 0.,
                        (f > 1).sum()/max(1, (f > -1).sum()), pos.sum()/(support+prob[~inside].sum()),
                        (prob*(1-prob)).sum()/support]
            feats[key] = box+post
    m.require(feats.keys() == eligible, "Missing score rows")
    return np.asarray([feats[k] for k in keys]), sha256(inp).hexdigest()


def fit(root, folder):
    gt = r.fit_gt(root)
    rows, digest = m.predictions(folder, {i["id"]: [800, 800] for i in gt["images"]})
    m.require(digest == r.FIT_SHA, "FIT prediction identity")
    keys, x, y = r.extract(rows, gt)
    aux, qhash = query_features(folder, rows, keys)
    x = np.column_stack([x, aux])
    models, oof = {}, {}
    ids = np.array([k[0] for k in keys])
    groups = np.array(sorted(i["id"] for i in gt["images"]))
    for name, dim in BRANCHES.items():
        q = np.full(len(x), np.nan)
        for _, v in r.KFold(5, shuffle=True, random_state=r.SEED).split(groups):
            test = np.isin(ids, groups[v])
            mod = r.model().fit(x[~test, :dim], y[~test, 0])
            q[test] = mod.predict(x[test, :dim])
        m.require(np.isfinite(q).all(), "Incomplete OOF predictions")
        oof[name] = m.coco_score(gt, r.rescored(rows, keys, q, ALPHA))[0]
        models[name] = r.model().fit(x[:, :dim], y[:, 0])
        print("FIT OOF", name, oof[name]["AP"], flush=True)
    return models, dict(fit_sha256=digest, query_sha256=qhash, oof=oof,
                        features=r.FEATURES+BOX+POST, dimensions=BRANCHES, alpha=ALPHA)


def apply(task):
    models, root, work, seed, arms = task
    gt, _ = m.ground_truth(root, "dev")
    imgs = {i["id"]: [800, 800] for i in gt["images"]}
    folder = work/seed/"dev/last"
    rows, digest = m.predictions(folder, imgs)
    keys, x, _ = r.extract(rows)
    aux, qhash = query_features(folder, rows, keys)
    x = np.column_stack([x, aux])
    estimates = {nm: models[nm].predict(x[:, :dim]) for nm, dim in BRANCHES.items()}
    results = {}
    for arm in arms:
        if arm == "raw":
            dets, original = rows, digest
        else:
            dets, original = m.predictions(work/"nora"/(seed+"_last")/arm, imgs)
            m.require(dets.keys() == rows.keys() and all(
                d["score"] == rows[k]["score"] for k, d in dets.items()), "NORA mismatch")
        scores = {"native": m.coco_score(gt, dets)[0]}
        for nm, q in estimates.items():
            scores[nm] = m.coco_score(gt, r.rescored(dets, keys, q, ALPHA))[0]
        results[arm] = dict(predictions_sha256=original, coco=scores)
        print(seed, arm, {nm: (round(row["AP"], 4), round(row["AP75"], 4))
                          for nm, row in scores.items()}, flush=True)
    return seed, dict(stock_sha256=digest, query_sha256=qhash, candidates=len(rows),
                      rescored=len(keys), arms=results)


def main():
    p = r.argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "fit", "out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["raw", "mean8"])
    a = p.parse_args()
    models, training = fit(a.root, a.fit)
    jobs = [(models, a.root, a.work, seed, a.arms) for seed in ("5202", "5203")]
    with ProcessPoolExecutor(2) as executor:
        results = dict(executor.map(apply, jobs))
    r.write(a.out, dict(split="DEV705", gt=1782, gt_sha256=m.DEV_SHA, training=training,
                        notes=["Exploratory single-view, same alpha. Unedited ranks applied to raw and NORA.",
                               "Only 32 to 1023 px candidates have posterior features. Others use missing values."],
                        results=results))


if __name__ == "__main__":
    main()
