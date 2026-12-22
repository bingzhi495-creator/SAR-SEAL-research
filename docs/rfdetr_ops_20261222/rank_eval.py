"""Apply the FIT-selected reranker without dropping, merging or editing any mask.

Example: python rank_eval.py --root ROOT --fit FIT109/capture --selection rank/fit.json
  --runs 5202_base=.../5202/dev/base 5203_base=.../5203/dev/base --out rank/base.json
"""
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rank as r


def init(args):
    global gt, images, choice, models
    models, fit_report = r.fit(args.root, args.fit, select=False)
    choice = r.json.loads(args.selection.read_bytes())
    for name in ("sklearn", "images", "learned_support", "features", "fit_predictions_sha256", "seed", "model"):
        r.m.require(choice[name] == fit_report[name], "FIT mismatch " + name)
    gt, _ = r.m.ground_truth(args.root, "dev")
    images = {i["id"]: [i["height"], i["width"]] for i in gt["images"]}


def compute(job):
    spec, controls = job
    tag, path = spec.split("=", 1)
    rows, digest = r.m.predictions(Path(path), images)
    scores = {"native": r.m.coco_score(gt, rows)[0]}
    keys, x, _ = r.extract(rows)
    for name in (models if controls else [choice["selected"]]):
        dim, _ = r.ARMS[name]
        y = models[name].predict(x[:, :dim])
        ranked = r.rescored(rows, keys, y, choice["arms"][name]["alpha"])
        r.m.require(ranked.keys() == rows.keys() and
                    all(ranked[k]["segmentation"] is rows[k]["segmentation"] for k in rows),
                    "Changes beyond score")
        scores[name] = r.m.coco_score(gt, ranked)[0]
        alpha = choice["arms"][choice["selected"]]["alpha"]
        if controls and alpha != choice["arms"][name]["alpha"]:
            same = r.rescored(rows, keys, y, alpha)
            scores[name + "_same_alpha"] = r.m.coco_score(gt, same)[0]
    return tag, dict(predictions_sha256=digest, candidates=len(rows), rescored=len(keys), coco=scores)


def main():
    p = r.argparse.ArgumentParser(description=__doc__)
    for key in ("root", "fit", "selection", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--controls", nargs="*", default=[])
    a = p.parse_args()
    selection = r.json.loads(a.selection.read_bytes())
    report = dict(split="DEV705", images=705, gt=1782, gt_sha256=r.m.DEV_SHA,
                  selection_sha256=r.sha256(a.selection.read_bytes()).hexdigest(),
                  units="COCO percentage points", selected=selection["selected"], results={})
    jobs = [(spec, spec.split("=", 1)[0] in a.controls) for spec in a.runs]
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a,)) as pool:
        for name, row in pool.map(compute, jobs):
            r.m.require(name not in report["results"], "Repeated tag")
            report["results"][name] = row
            print(name, {k: (round(v["AP"], 5), round(v["AP75"], 5)) for k, v in row["coco"].items()},
                  flush=True)
    r.write(a.out, report)


if __name__ == "__main__":
    main()
