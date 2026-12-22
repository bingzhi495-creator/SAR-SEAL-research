"""Single-view experiments on already closed last+mean8 predictions.

Phase fit selects a mixture on 5202 FIT109 only. Phase eval also records a
development search, explicitly distinct from the cross-fitted choice. Phase
export writes the chosen predictions for rank_export.py verify.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank as r
from rank import m, np, mask, json, sha256
import rank_query as query
import rank_export as saved
from sklearn.ensemble import ExtraTreesRegressor


SEEDS = ("5202", "5203")
ALPHA = (.15, .25, .30, .35, .4, .5, .6, .7, .8, .9)
REFERENCE = "context_0.30"
FAMILIES = ("context", "posterior", "query", "extra", "blend", "ensemble")


class Sweep:
    """Score all-area AP and AP75 with all detections retained.

    Assumptions verified here: one class, no ignored labels, up to 100 rows.
    Score-ordered one-to-one matching is recomputed for every threshold.
    Check selected scores with the standard COCO evaluator before export.
    """

    def __init__(self, gt, rows, keys):
        buckets = {a["id"]: [] for a in gt["images"]}
        labels = {i: [] for i in buckets}
        for a in gt["annotations"]:
            m.require(a["category_id"] == 1 and not a.get("iscrowd") and not a.get("ignore")
                      and 0 <= a["area"] <= 1e10, "Unexpected label for all-area AP")
            labels[a["image_id"]].append(mask.merge(mask.frPyObjects(a["segmentation"], 800, 800)))
        for k in rows:
            buckets[k[0]].append(k)
        order, best, columns = [], [], []
        self.special = []
        self.n = 0
        for i in sorted(buckets):
            ids, g = buckets[i], labels[i]
            m.require(len(ids) <= 100, "Candidate cap exceeded")
            if not ids:
                self.n += len(g)
                continue
            ov = np.asarray(mask.iou([rows[k]["segmentation"] for k in ids], g, [0]*len(g))) if g else None
            if g and ((ov >= .5).sum(axis=1) > 1).any():
                self.special.append((np.arange(len(ids))+len(order), ov))
                ov = None
            if ov is None:
                best.extend(np.zeros(len(ids)))
                columns.extend(np.zeros(len(ids)))
            else:
                best.extend(ov.max(axis=1))
                columns.extend(self.n + ov.argmax(axis=1))
            order.extend(ids)
            self.n += len(g)
        self.best = np.asarray(best)
        self.columns = np.asarray(columns, int)
        pos = {k: i for i, k in enumerate(order)}
        self.active = np.array([pos[k] for k in keys])
        self.orig = np.array([rows[k]["score"] for k in order])
        self.thr = np.linspace(.50, .95, 10)
        self.rec = np.linspace(0., 1., 101)

    def measure(self, active):
        s = self.orig.copy()
        s[self.active] = active
        order = np.argsort(-s, kind="stable")
        loc = np.empty_like(order)
        loc[order] = np.arange(len(s))
        special = [(indices, ov, np.argsort(loc[indices])) for indices, ov in self.special]
        aps = []
        for t in self.thr:
            first = np.full(self.n, len(s), dtype=int)
            good = self.best >= t
            np.minimum.at(first, self.columns[good], loc[good])
            hits = list(first[first < len(s)])
            for indices, ov, idx in special:
                available = np.ones(ov.shape[1], bool)
                for j in idx:
                    candidate = np.flatnonzero((ov[j] >= t) & available)
                    if candidate.size:
                        target = candidate[::-1][np.argmax(ov[j][candidate[::-1]])]
                        available[target] = False
                        hits.append(loc[indices[j]])
            at = np.sort(hits)
            tp = np.arange(1, len(at)+1)
            curve = np.maximum.accumulate((tp/(at+1))[::-1])[::-1]
            idx = np.searchsorted(tp/self.n, self.rec)
            aps.append(float(np.r_[curve, 0.][idx].mean()*100))
        return dict(AP=float(np.mean(aps)), AP50=aps[0], AP75=aps[5], AP90=aps[8])


def inputs(ctx, aux):
    # A missing posterior is identified by the original published area gate.
    full = np.column_stack([ctx, aux])
    return dict(context=ctx, posterior=np.column_stack([ctx, aux[:, len(query.BOX):]]),
                query=full, extra=np.nan_to_num(full, nan=-1.))


def fit_models(x, target):
    return {nm: (ExtraTreesRegressor(n_estimators=160, min_samples_leaf=12,
                                     max_features=.7, random_state=r.SEED, n_jobs=1)
                 if nm == "extra" else r.model()).fit(matrix, target) for nm, matrix in x.items()}


def estimate(models, x):
    z = {name: np.clip(models[name].predict(matrix), 0., 1.) for name, matrix in x.items()}
    z["blend"] = (z["context"]+z["query"])/2
    z["ensemble"] = (z["context"]+z["query"]+z["posterior"]+z["extra"])/4
    return z


def combine(scores, estimates):
    return {f"{name}_{alpha:.2f}": (1-alpha)*scores + alpha*y
            for name, y in estimates.items() for alpha in ALPHA}


def check(off, fast):
    m.require(max(abs(off[k]-v) for k, v in fast.items()) < 1e-8, "COCO check failed")


def train(a, select):
    truth = r.fit_gt(a.root)
    rows, digest = m.predictions(a.fit, {im["id"]: [800, 800] for im in truth["images"]})
    m.require(digest == r.FIT_SHA, "Unexpected FIT stream")
    keys, xx, targets = r.extract(rows, truth)
    aux, qsha = query.query_features(a.fit, rows, keys)
    x = inputs(xx, aux)
    target = targets[:, 0]
    if select:
        ids = np.array([k[0] for k in keys])
        groups = np.array(sorted(i["id"] for i in truth["images"]))
        q = {name: np.full(len(keys), np.nan) for name in FAMILIES}
        for _, held in r.KFold(5, shuffle=True, random_state=r.SEED).split(groups):
            test = np.isin(ids, groups[held])
            models = fit_models({k: v[~test] for k, v in x.items()}, target[~test])
            for name, v in estimate(models, {k: v[test] for k, v in x.items()}).items():
                q[name][test] = v
        m.require(all(np.isfinite(v).all() for v in q.values()), "Invalid cross-fitted estimates")
        measures = Sweep(truth, rows, keys)
        combined = combine(xx[:, 0], q)
        table = {nm: measures.measure(v) for nm, v in combined.items()}
        best = max(table, key=lambda k: table[k]["AP"])
        for name in (REFERENCE, best):
            check(m.coco_score(truth, r.rescored(rows, keys, combined[name], 1.))[0], table[name])
        report = dict(selected=best, floor=r.FLOOR, fit_predictions_sha256=digest, fit_query_sha256=qsha,
                      candidates=len(rows), rescored=len(keys), images=109, annotations=len(truth["annotations"]),
                      seed=r.SEED, folds=5, selected_by="FIT109 pooled out-of-fold AP", oof=table,
                      features=r.FEATURES+query.BOX+query.POST, sklearn=r.sklearn.__version__,
                      definitions=["context uses 19 geometry and support features.",
                                   "posterior appends logit statistics, query also includes box features.",
                                   "extra uses 160 randomized trees with all features and missing coded as -1.",
                                   "blend averages context and query. ensemble averages all four learners.",
                                   "All use original-score one-to-one threshold hits on base 5202 FIT109."])
        r.write(a.out/"fit.json", report)
        print("FIT", best, table[best], "reference", table[REFERENCE], flush=True)
    return fit_models(x, target)


def dev(task):
    a, seed, models = task
    truth, _ = m.ground_truth(a.root, "dev")
    imgs = {i["id"]: [800, 800] for i in truth["images"]}
    folder = a.work/seed/"dev/last"
    base, base_sha = m.predictions(folder, imgs)
    edited, digest = m.predictions(a.work/"nora"/(seed+"_last")/"mean8", imgs)
    m.require(base.keys() == edited.keys() and all(
        base[k]["score"] == edited[k]["score"] for k in edited), "Different native scores")
    keys, x, _ = r.extract(edited)
    aux, qsha = query.query_features(folder, base, keys)
    # Context uses the final mean8 mask. Query auxiliaries use unedited boxes,
    # masks and native logits, preserving original feature eligibility.
    estimates = estimate(models, inputs(x, aux))
    combined = combine(x[:, 0], estimates)
    fast = Sweep(truth, edited, keys)
    table = {name: fast.measure(v) for name, v in combined.items()}
    checks = json.loads((a.work/"rank/nora_last.json").read_bytes())["results"][seed+"_last_mean8"]
    m.require(checks["predictions_sha256"] == digest, "Wrong mean8 input")
    check(checks["coco"]["context"], table[REFERENCE])
    check(checks["coco"]["native"], fast.measure(x[:, 0]))
    # One control leaves the original detection scores unchanged and limits
    # NORA to predictions whose axis-aligned short box side is <=16 px.
    narrow = {k: (edited[k] if min(mask.toBbox(v["segmentation"])[2:]) <= 16 else v)
              for k, v in base.items()}
    narrow_result = m.coco_score(truth, narrow)[0]
    path = a.out/(seed+"_scores_PRIVATE.npz")
    np.savez(path, keys=np.asarray(keys), **combined)
    best = max(table, key=lambda k: table[k]["AP"])
    print("DEV diagnostic", seed, best, table[best], "reference", table[REFERENCE], flush=True)
    return seed, dict(stock_sha256=base_sha, predictions_sha256=digest, query_sha256=qsha,
                      cached_scores_sha256=sha256(path.read_bytes()).hexdigest(), candidates=len(edited),
                      rescored=len(keys), original_score_narrow_only=narrow_result, sweep=table)


def evaluate(a):
    fit = json.loads((a.out/"fit.json").read_bytes())
    models = train(a, False)
    with ProcessPoolExecutor(2) as ex:
        by_seed = dict(ex.map(dev, [(a, s, models) for s in SEEDS]))
    delta = {name: {s: by_seed[s]["sweep"][name]["AP"]-by_seed[s]["sweep"][REFERENCE]["AP"]
                    for s in SEEDS} for name in fit["oof"]}
    best = max(delta, key=lambda k: min(delta[k].values()))
    result = dict(split="DEV705", gt=1782, gt_sha256=m.DEV_SHA, scores=by_seed,
                  fit_selected=fit["selected"], reference=REFERENCE, dev_selected=best,
                  dev_rule="Exploratory maximum of the smaller AP gain over context_0.30 in two detector seeds.",
                  dev_selected_gain=delta[best], fit_selected_gain=delta[fit["selected"]])
    print("FIT choice", fit["selected"], delta[fit["selected"]], "DEV optimum", best, delta[best])
    r.write(a.out/"sweep.json", result)


def export(a):
    state = json.loads((a.out/"sweep.json").read_bytes())
    truth, _ = m.ground_truth(a.root, "dev")
    for criterion in ("fit_selected", "dev_selected"):
        winner = state[criterion]
        if criterion == "dev_selected" and winner == state["fit_selected"]:
            continue
        dest = a.out/criterion
        selection = dict(selected=winner, floor=r.FLOOR, criterion=criterion)
        r.write(dest/"selection.json", selection)
        sha = sha256((dest/"selection.json").read_bytes()).hexdigest()
        report = dict(selected=winner, selection_sha256=sha, gt_sha256=m.DEV_SHA, results={})
        for seed in SEEDS:
            cached = state["scores"][seed]
            path = a.out/(seed+"_scores_PRIVATE.npz")
            m.require(sha256(path.read_bytes()).hexdigest() == cached["cached_scores_sha256"], "Cache mismatch")
            with np.load(path, allow_pickle=False) as z:
                keys = [tuple(key) for key in z["keys"]]
                updated = z[winner].copy()
            folder = a.work/"nora"/(seed+"_last")/"mean8"
            rows, digest = m.predictions(folder, {i["id"]: [800, 800] for i in truth["images"]})
            queryrows, qsha = saved.read(a.work/seed/"dev/last/QUERIES_PRIVATE.jsonl")
            original, source = saved.read(folder/m.STOCK)
            m.require(digest == source == cached["predictions_sha256"] and
                      qsha == cached["query_sha256"], "Inputs changed before export")
            ranked = r.rescored(rows, keys, updated, 1.)
            values = m.coco_score(truth, ranked)[0]
            check(values, cached["sweep"][winner])
            native = json.loads((a.work/"rank/nora_last.json").read_bytes())["results"][seed+"_last_mean8"]
            scores = {k: v["score"] for k, v in ranked.items()}
            by_id = saved.lookup(queryrows)
            item = dest/seed
            item.mkdir(exist_ok=False)
            with (item/saved.OUTPUT).open("xb") as f:
                for row in original:
                    record = saved.rerank(row, by_id[row["image_id"]], scores)
                    f.write((saved.encode(record)+"\n").encode("utf-8"))
            ticket = dict(stock_sha256=digest, queries_sha256=qsha, selection_sha256=sha,
                          sorted_sha256=sha256((item/saved.OUTPUT).read_bytes()).hexdigest(),
                          branch=winner, alpha=float(winner.rsplit("_", 1)[-1]), floor=r.FLOOR, rescored=len(keys))
            r.write(item/"receipt.json", ticket)
            report["results"][seed] = dict(predictions_sha256=digest, candidates=len(rows), rescored=len(keys),
                                           coco={"native": native["coco"]["native"], winner: values})
            print(criterion, seed, winner, values, flush=True)
        r.write(dest/"reference.json", report)


def main():
    p = r.argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "eval", "export"])
    for key in ("root", "work", "fit", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    a = p.parse_args()
    if a.mode == "fit":
        train(a, True)
    elif a.mode == "eval":
        evaluate(a)
    else:
        export(a)


if __name__ == "__main__":
    main()
