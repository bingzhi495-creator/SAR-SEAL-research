"""Persist the two blend weights on shared FIT109 regressors and transfer scores.

The save command uses only FIT109 to reconstruct the fitted estimators. Confirm
both mixtures exactly reproduce the corresponding closed single-view score
arrays before transferring them. Use only locally generated trusted bundles.
"""
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank_joint as j
from rank_joint import m, r, query, saved, np, sha256, json
import joblib


def load_models(path):
    receipt = json.loads((path/"models.json").read_bytes())
    data = (path/"estimators_PRIVATE.joblib").read_bytes()
    m.require(sha256(data).hexdigest() == receipt["sha256"] and
              receipt["sklearn"] == r.sklearn.__version__, "Local bundle changed")
    # joblib is a pickle format. Only load your own output of the save step.
    return joblib.load(BytesIO(data)), receipt


def features(folder, stream, imgs):
    raw, raw_sha = m.predictions(folder, imgs)
    edited, digest = m.predictions(stream, imgs)
    m.require(raw.keys() == edited.keys() and all(
        raw[k]["score"] == edited[k]["score"] for k in edited), "Raw and edited scores differ")
    keys, x, _ = r.extract(edited)
    aux, qhash = query.query_features(folder, raw, keys)
    return edited, keys, x, aux, raw_sha, digest, qhash


def check_saved(task):
    a, seed = task
    models, _ = load_models(a.models)
    truth, _ = m.ground_truth(a.root, "dev")
    data = features(a.work/seed/"dev/last", a.work/"nora"/(seed+"_last")/"mean8",
                    {i["id"]: [800, 800] for i in truth["images"]})
    _, keys, x, aux, raw, digest, qhash = data
    cache = a.joint/(seed+"_scores_PRIVATE.npz")
    known = json.loads((a.joint/"sweep.json").read_bytes())["scores"][seed]
    m.require(raw == known["stock_sha256"] and digest == known["predictions_sha256"] and
              qhash == known["query_sha256"] and sha256(cache.read_bytes()).hexdigest()
              == known["cached_scores_sha256"], "Previous experiment inputs changed")
    updated = j.combine(x[:, 0], j.estimate(models, j.inputs(x, aux)))
    with np.load(cache, allow_pickle=False) as z:
        m.require(np.array_equal(z["keys"], keys), "Key mismatch")
        for name, v in updated.items():
            m.require(np.array_equal(z[name], v), "Regressor replay differs for "+name)
    return seed, dict(rescored=len(keys), exact_configurations=len(updated))


def save(a):
    fit = json.loads((a.joint/"fit.json").read_bytes())
    m.require(fit["fit_predictions_sha256"] == r.FIT_SHA and fit["sklearn"] == r.sklearn.__version__,
              "FIT mismatch")
    models = j.train(a, False)
    a.models.mkdir(parents=True, exist_ok=False)
    path = a.models/"estimators_PRIVATE.joblib"
    joblib.dump(models, path, compress=3)
    receipt = dict(sha256=sha256(path.read_bytes()).hexdigest(), sklearn=r.sklearn.__version__,
                   fit_sha256=sha256((a.joint/"fit.json").read_bytes()).hexdigest(),
                   components=list(models), settings={})
    for method in ("fit_selected", "dev_selected"):
        settings = json.loads((a.joint/method/"selection.json").read_bytes())
        m.require(settings["selected"].startswith("ensemble_"), "Unexpected blend rule")
        receipt["settings"][method] = settings
    r.write(a.models/"models.json", receipt)
    with ProcessPoolExecutor(2) as workers:
        check = dict(workers.map(check_saved, [(a, s) for s in j.SEEDS]))
    r.write(a.models/"model_parity.json", dict(model_sha256=receipt["sha256"], results=check))
    print(check)


def transfer(task):
    a, tag, stream, folder = task
    models, receipt = load_models(a.models)
    proof = json.loads((a.models/"model_parity.json").read_bytes())
    m.require(receipt["sha256"] == proof["model_sha256"], "Unverified estimators")
    truth, _ = m.ground_truth(a.root, "dev")
    data = features(folder, stream, {i["id"]: [800, 800] for i in truth["images"]})
    edited, keys, x, aux, raw_sha, digest, qhash = data
    estimates = j.estimate(models, j.inputs(x, aux))
    updated = j.combine(x[:, 0], estimates)
    winner = receipt["settings"]["dev_selected"]["selected"]
    m.require(winner == "ensemble_0.50", "DEV blend changed")
    original, src = saved.read(stream/m.STOCK)
    queries, qdigest = saved.read(folder/"QUERIES_PRIVATE.jsonl")
    m.require(src == digest and qhash == qdigest, "Transfer input changed")
    by_id = saved.lookup(queries)
    scores = {"native": m.coco_score(truth, edited)[0]}
    for name in (j.REFERENCE, "context_0.50", "ensemble_0.80", winner):
        ranked = r.rescored(edited, keys, updated[name], 1.)
        scores[name] = m.coco_score(truth, ranked)[0]
    out = a.out/tag
    out.mkdir(parents=True, exist_ok=False)
    values = {k: d["score"] for k, d in ranked.items()}
    with (out/saved.OUTPUT).open("xb") as f:
        for row in original:
            result = saved.rerank(row, by_id[row["image_id"]], values)
            f.write((saved.encode(result)+"\n").encode("utf-8"))
    ticket = dict(stock_sha256=digest, queries_sha256=qhash, feature_stream_sha256=raw_sha,
                  selection_sha256=sha256((a.out/"selection.json").read_bytes()).hexdigest(),
                  sorted_sha256=sha256((out/saved.OUTPUT).read_bytes()).hexdigest(),
                  branch=winner, alpha=.5, floor=r.FLOOR, rescored=len(keys))
    r.write(out/"receipt.json", ticket)
    print(tag, {k: (round(v["AP"], 5), round(v["AP75"], 5)) for k, v in scores.items()}, flush=True)
    return tag, dict(predictions_sha256=digest, candidates=len(edited), rescored=len(keys), coco=scores,
                     feature_stream_sha256=raw_sha, query_sha256=qhash)


def main():
    p = r.argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("save", "transfer"))
    for name in ("root", "models", "work", "fit", "joint", "out"):
        p.add_argument("--"+name, type=Path, required=name in ("root", "models"))
    p.add_argument("--runs", nargs="+")
    p.add_argument("--queries", nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.mode == "save":
        save(a)
        return
    runs, queries = ({k: Path(v) for k, v in (s.split("=", 1) for s in specs)}
                     for specs in (a.runs, a.queries))
    m.require(len(runs) == len(a.runs) == len(a.queries) and runs.keys() == queries.keys()
              and all(k not in ("", ".", "..") and Path(k).name == k for k in runs), "Invalid tags")
    a.out.mkdir(parents=True, exist_ok=False)
    meta = json.loads((a.models/"models.json").read_bytes())
    select = meta["settings"]["dev_selected"]
    r.write(a.out/"selection.json", select)
    with ProcessPoolExecutor(a.workers) as pool:
        results = dict(pool.map(transfer, [(a, key, val, queries[key]) for key, val in runs.items()]))
    report = dict(selected=select["selected"], gt_sha256=m.DEV_SHA,
                  selection_sha256=sha256((a.out/"selection.json").read_bytes()).hexdigest(),
                  model_sha256=meta["sha256"], results=results)
    r.write(a.out/"reference.json", report)


if __name__ == "__main__":
    main()
