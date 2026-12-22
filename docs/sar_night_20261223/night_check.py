"""CPU-only final validation check of the two overnight model families.

Each candidate has runs/NAME/scores.json and runs/NAME/pred/{receipt.json,*.jsonl}.
Only OUT/checks.json is an aggregate for publication. OUT/private stays local.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rfdetr_prompt_20261222"))
import evaluate as strict
import independent
import numpy as np

PRIMARY = "main_quality"
BASELINES = {"own": ("ref", PRIMARY), "extended": ("rfref", "main_certainty")}
DRAWS = 1000
check = strict.require
digest = strict.digest


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=independent.unique)


def token(name):
    check(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,99}", name)
          and not name.endswith("."), "Expected a run or readout name without a path")
    return name


def evidence(night, board):
    """Check summary identities and file hashes before looking at the ranking."""
    runs = {}
    for entry in board["runs"]:
        name = token(entry["name"])
        family = entry["family"]
        check(family in BASELINES and name.lower() not in {k.lower() for k in runs},
              "Unknown family or repeated run name")
        for key, (ref, _) in BASELINES.items():
            check(name != ref or key == family, "Reference belongs to another family")
        folder = night / "runs" / name
        pred = folder / "pred"
        scores = read(folder / "scores.json")
        receipt = read(pred / "receipt.json")
        meta = receipt["meta"]
        gt_sha, names_sha, images, annotations = independent.SPECS["val"]
        check((scores["split"], scores["gt_sha256"], scores["sorted_names_sha256"],
               scores["images"], scores["annotations"], scores["groups"]) ==
              ("val", gt_sha, names_sha, images, annotations, 20), "Unexpected validation population")
        check(scores["metric"] == "COCO segm" and scores["units"] == "percent"
              and scores["max_dets"] == [1, 10, 100] and not meta["oracle"]
              and (meta["split"], meta["roster"], meta["images"]) == ("val", names_sha, images),
              "Bad evaluation settings or proposal receipt")
        arms = scores["results"]
        check(PRIMARY in arms, "Missing primary readout in " + name)
        for arm, record in arms.items():
            path = pred / (token(arm) + ".jsonl")
            check(record["sha256"] == receipt["results"][arm]["sha256"] == digest(path),
                  "Prediction differs from record in " + name + "/" + arm)
            check(0 <= record["metrics"]["AP"] <= 100, "Bad AP")
        check(receipt["results"][PRIMARY]["config"] == ["main", .5, .72, .5, .15, 2., 2],
              "Primary readout settings changed")
        claimed = entry["metrics"]
        check("AP" in claimed and all(math.isclose(float(v), arms[PRIMARY]["metrics"][k],
                                                 abs_tol=.000051, rel_tol=0)
              for k, v in claimed.items() if k in arms[PRIMARY]["metrics"]),
              "Board does not match main_quality for " + name)
        runs[name] = dict(family=family, arms=arms, pred=pred, proposal=receipt["proposal"],
                          scores_sha256=digest(folder / "scores.json"),
                          receipt_sha256=digest(pred / "receipt.json"))
    check("ref" in runs, "Need the completed own-family ref run")
    return runs


class Checker:
    def __init__(self, gt, private, runs):
        self.gt, self.private, self.runs = gt, private, runs
        self.draws, self.checked = {}, {}
        db, groups = strict.ground_truth(gt, "val")
        n = len(set(groups.values()))
        check(n == 20, "Expected twenty validation prefixes")
        rng = np.random.default_rng(strict.SEED)
        weights = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n)/n, size=DRAWS)])
        den = weights @ np.bincount([groups[t["image_id"]] for t in db["annotations"]], minlength=n)
        check(den.min() > 0 and den[0] == 1912, "Bad bootstrap denominator")
        self.weight_sha = sha256(weights.astype("<i4").tobytes()).hexdigest()
        strict.initialize(db, groups, weights, den)

    def verify(self, name, arm=PRIMARY):
        label = name + "/" + arm
        if label in self.checked:
            return label
        run = self.runs[name]
        old = run["arms"][arm]
        pred = run["pred"]
        _, result, samples = strict.score((label, pred / (arm+".jsonl"), old["sha256"]))
        check(all(old[k] == result[k] for k in ("detections", "empty_images", "unsorted_images"))
              and all(abs(old["metrics"][k]-v) < 1e-9 for k, v in result["metrics"].items()),
              "Strict re-score mismatch for " + label)
        directory = self.private / name
        report = directory / (arm + ".json")
        independent.run(argparse.Namespace(gt=self.gt, directory=pred, name=arm, split="val",
                                         out=report, export=directory / (arm + ".coco.json")))
        other = read(report)
        check(other["exact_detections_and_order"] and other["receipt_sha256"] == run["receipt_sha256"]
              and all(result[k] == other[k] for k in ("sha256", "detections", "empty_images"))
              and all(abs(result["metrics"][k]-v) < 1e-9 for k,v in other["metrics"].items()),
              "Independent COCO round trip mismatch for " + label)
        self.draws[label] = samples
        self.checked[label] = dict(**result, proposal_sha256=run["proposal"],
            receipt_sha256=run["receipt_sha256"], scores_sha256=run["scores_sha256"],
            independent={k: other[k] for k in ("metrics", "coco_sha256", "exact_detections_and_order",
                                               "python", "numpy", "pycocotools")})
        return label

    def contrast(self, arm, control):
        diff = self.draws[arm] - self.draws[control]
        low, high = np.quantile(diff[1:], [.025, .975], axis=0)
        intervals = {k: dict(delta=float(diff[0,j]), lo=float(low[j]), hi=float(high[j]))
                     for j,k in enumerate(strict.PAIRED)}
        return dict(arm=arm, control=control, paired=intervals,
                    same_proposal_receipt=self.checked[arm]["proposal_sha256"] ==
                                          self.checked[control]["proposal_sha256"])

    def family(self, family):
        ref, original = BASELINES[family]
        def ap(name):
            return self.runs[name]["arms"][PRIMARY]["metrics"]["AP"]
        ranking = sorted((name for name, row in self.runs.items() if row["family"] == family),
                         key=lambda name: (-ap(name), name != ref, name))
        if not ranking:
            return dict(status="no_runs")
        best = ranking[0]
        winner = self.verify(best)
        item = dict(primary=PRIMARY, selected=best, reference=ref,
                    ranking=[dict(name=k, AP=ap(k)) for k in ranking])
        if ref not in ranking:
            return dict(item, status="missing_reference")
        baseline = self.verify(ref)
        item.update(status="verified", above_reference=ap(best)>ap(ref),
                    vs_reference=self.contrast(winner, baseline))
        if original != PRIMARY:
            previous = self.verify(ref, original)
            item["vs_original_readout"] = self.contrast(winner, previous)
        challengers = [k for k in ranking if k != ref]
        if best == ref and challengers:
            item["best_challenger_vs_reference"] = self.contrast(self.verify(challengers[0]), baseline)
        if ap(best) > ap(ref):
            arms = self.runs[best]["arms"]
            alternatives = sorted((k for k in arms if k != PRIMARY),
                                  key=lambda k: (-arms[k]["metrics"]["AP"], k))
            if alternatives:
                alt = self.verify(best, alternatives[0])
                item["exploratory_same_boxes"] = dict(readouts_considered=len(alternatives),
                    best_alternative=alternatives[0], vs_primary=self.contrast(alt, winner))
        return item


def main(a):
    path = a.night / "board.json"
    board_sha = digest(path)
    runs = evidence(a.night, read(path))
    gt = a.root / "annotations/train2017.json"
    checker = Checker(gt, a.out / "private", runs)
    a.out.mkdir(parents=True, exist_ok=False)
    groups = {k: checker.family(k) for k in BASELINES}
    check(board_sha == digest(path) and digest(gt) == independent.SPECS["val"][0],
          "Board or annotations changed during re-score")
    for row in runs.values():
        check(digest(row["pred"] / "receipt.json") == row["receipt_sha256"]
              and digest(row["pred"].parent / "scores.json") == row["scores_sha256"],
              "Run summary changed during re-score")
    summary = dict(split="val", images=552, annotations=1912, groups=20, metric="COCO segm",
        max_dets=[1,10,100], units="percent, differences in AP points", draws=DRAWS,
        seed=strict.SEED, weights_sha256=checker.weight_sha, board_sha256=board_sha,
        gt_sha256=independent.SPECS["val"][0], sorted_names_sha256=independent.SPECS["val"][1],
        scorer_sha256=digest(Path(strict.__file__)), independent_sha256=digest(Path(independent.__file__)),
        check_sha256=digest(Path(__file__)), primary=PRIMARY,
        selection="Highest main_quality AP within each family including reference. Ties prefer reference then run name.",
        interpretation="Paired 95% percentile intervals over scene prefixes for fixed predictions, arm minus control. "
                       "Validation-selected. No adjustment for search or retraining variability. "
                       "Alternative readouts are exploratory and cannot replace the primary.",
        families=groups, checked=checker.checked)
    with (a.out / "checks.json").open("x", encoding="utf8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print("Verified", len(checker.checked), "readouts from", len(runs), "runs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "night", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    main(parser.parse_args())
