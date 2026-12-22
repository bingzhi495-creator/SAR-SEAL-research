"""Re-score completed native DEV705 predictions and pair by common detector seeds.

python paired_runs.py --root DATA --manifest private.json --out NEW_DIR --workers 4

Manifest example (paths may be absolute or relative to the manifest):
{"cases":{"anchor":{"5202":"a.jsonl","5203":"b.jsonl"},"arm":{"5202":"c.jsonl"}},
 "ref":"anchor","comparisons":[["arm","anchor"]]}
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rfdetr_main_20261222"))
import score
import numpy as np


SEEDS = ("5202", "5203")
METRICS = ("AP", "AP50", "AP75", "APs", "APm", "APl", "AP90", "AR100")
DRAWS, RNG_SEED, GROUPS = 1000, 20261222, 28
require = score.m.require


def unique_keys(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "Repeated manifest key")
    return result


def read_manifest(path):
    raw = path.read_bytes()
    spec = json.loads(raw, object_pairs_hook=unique_keys)
    cases, ref, pairs = spec["cases"], spec["ref"], spec.get("comparisons", [])
    require(isinstance(cases, dict) and ref in cases and isinstance(pairs, list), "Invalid manifest")
    # Only named configurations, digests and aggregate counts enter public reports.
    inputs, files, tasks = {}, {}, {}
    for name, slots in cases.items():
        require(name.strip() and not re.search(r"^[\\/]|[A-Za-z]:[\\/]|[\r\n]", name),
                "Use a configuration name without absolute paths")
        require(isinstance(slots, dict) and slots and set(slots) <= set(SEEDS),
                "Supply 5202 and/or 5203 for each configuration")
        inputs[name] = {}
        for seed in SEEDS:
            if seed not in slots:
                continue
            value = slots[seed]
            require(isinstance(value, str) and value, "Expected a JSONL filename")
            source = (path.parent / value).resolve()
            if source not in files:
                require(source.is_file(), f"Missing native export for {name} {seed}")
                files[source] = sha256(source.read_bytes()).hexdigest()
            digest = files[source]
            inputs[name][seed] = digest
            tasks.setdefault(digest, (name + " " + seed, source, digest))
    for pair in pairs:
        require(isinstance(pair, list) and len(pair) == 2 and all(k in cases for k in pair),
                "Each comparison needs two known case names")
    return inputs, ref, pairs, files, list(tasks.values()), sha256(raw).hexdigest()


def initialize(root):
    score.initialize(root, DRAWS, RNG_SEED)
    require(score.weights.shape == (DRAWS + 1, GROUPS) and len(score.gt["annotations"]) == 1782,
            "Wrong group count or split")


def evaluate(task):
    name, path, expected = task
    _, check = score.evaluate((name, path))
    require(check["sha256"] == expected and check["groups"] == GROUPS, "Paired input changed")
    # The ordinary COCO evaluator reports all eight metrics. The all-one draw
    # in paired.ap must reproduce the three metrics for which intervals exist.
    rows, digest = score.m.predictions(path, score.sizes)
    require(digest == expected and len(rows) == check["detections"], "COCO input changed")
    metrics, _ = score.m.coco_score(score.gt, rows)
    values = check["samples"]
    require(set(metrics) == set(METRICS) and all(np.isfinite(metrics[k]) for k in METRICS)
            and values.shape == (DRAWS + 1, len(score.PAIRED_METRICS))
            and np.isfinite(values).all(), "Invalid evaluation result")
    error = float(np.max(np.abs(values[0] - [metrics[k] for k in score.PAIRED_METRICS])))
    require(error <= 1e-9, "All-one bootstrap does not reproduce COCO")
    draw_sha = sha256(score.weights.astype("<i4").tobytes()).hexdigest()
    info = dict(sha256=digest, detections=len(rows), metrics=metrics, max_abs_difference=error)
    return digest, (info, values, draw_sha)


def means(inputs, results, seeds):
    return {k: float(np.mean([results[inputs[s]][0]["metrics"][k] for s in seeds]))
            for k in METRICS}


def intervals(values):
    return {key: dict(delta=v["delta"], lo=v["p025"], hi=v["p975"])
            for key, v in score.intervals(values).items()}


def compare(candidate, control, cases, results):
    a, b = cases[candidate], cases[control]
    common = [s for s in SEEDS if s in a and s in b]
    comparison = dict(candidate=candidate, control=control, n_common=len(common),
                      common_seeds=common, by_seed={}, paired_mean=None,
                      candidate_mean=None, control_mean=None)
    if common:
        effects = {s: results[a[s]][1] - results[b[s]][1] for s in common}
        comparison.update(candidate_mean=means(a, results, common),
                          control_mean=means(b, results, common),
                          by_seed={s: intervals(v) for s, v in effects.items()},
                          paired_mean=intervals(np.mean(list(effects.values()), axis=0)))
    return comparison


def summarize(inputs, ref, pairs, results, manifest_sha):
    draw_ids = {run[2] for run in results.values()}
    require(len(draw_ids) == 1, "Different bootstrap weights across workers")
    report = dict(split="DEV705", images=705, annotations=1782, groups=GROUPS, draws=DRAWS,
                  seed=RNG_SEED, ref=ref, case_count=len(inputs), unique_exports=len(results),
                  runs=sum(map(len, inputs.values())), manifest_sha256=manifest_sha,
                  gt_sha256=score.m.DEV_SHA, weights_i32le_sha256=draw_ids.pop(),
                  pycocotools=version("pycocotools"), numpy=np.__version__,
                  metrics=METRICS, paired_metrics=score.PAIRED_METRICS,
                  method="COCO segm maxDets=100. Case means use all available seeds. "
                         "Pair differences are candidate minus control in percentage points. "
                         "Average common-seed effects within each shared resample of filename "
                         "prefixes, then take the 2.5 and 97.5 percentiles. Intervals condition "
                         "on fixed predictions and do not adjust for model selection. "
                         "No common seed gives null estimates.",
                  cases={}, comparisons=[])
    for name, slots in inputs.items():
        report["cases"][name] = dict(
            n_seeds=len(slots), seeds={s: results[digest][0] for s, digest in slots.items()},
            mean=means(slots, results, slots), vs_ref=compare(name, ref, inputs, results))
    report["comparisons"] = [compare(a, b, inputs, results) for a, b in pairs]
    return report


def csv_rows(report):
    comparisons = [("ref", c["vs_ref"]) for c in report["cases"].values()]
    comparisons.extend(("extra", p) for p in report["comparisons"])
    for kind, pair in comparisons:
        name = pair["candidate"]
        case = report["cases"][name]
        row = dict(kind=kind, case=name, control=pair["control"], n_seeds=case["n_seeds"],
                   n_common=pair["n_common"], common_seeds="|".join(pair["common_seeds"]))
        for metric in METRICS:
            for seed in SEEDS:
                slot = case["seeds"].get(seed)
                row[metric + seed] = slot["metrics"][metric] if slot else None
            row["mean_" + metric] = case["mean"][metric]
        for metric in score.PAIRED_METRICS:
            for side in ("candidate", "control"):
                value = pair[side + "_mean"]
                row["paired_" + side + "_" + metric] = value[metric] if value else None
            for key in ("delta", "lo", "hi"):
                row[metric + "_" + key] = (pair["paired_mean"][metric][key]
                                            if pair["paired_mean"] else None)
        for seed in SEEDS:
            slot = case["seeds"].get(seed, {})
            for field in ("detections", "sha256"):
                row[field + "_" + seed] = slot.get(field)
        yield row


def run(a):
    require(a.workers >= 1 and not a.out.exists(), "Need positive workers and a new directory")
    inputs, ref, pairs, files, tasks, manifest_sha = read_manifest(a.manifest)
    count = min(len(tasks), a.workers)
    if count == 1:
        initialize(a.root)
        results = dict(map(evaluate, tasks))
    else:
        with ProcessPoolExecutor(count, initializer=initialize, initargs=(a.root,)) as pool:
            results = dict(pool.map(evaluate, tasks))
    require(sha256(a.manifest.read_bytes()).hexdigest() == manifest_sha and
            all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in files.items()),
            "Manifest or native export changed during evaluation")
    report = summarize(inputs, ref, pairs, results, manifest_sha)
    raw = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    rows = list(csv_rows(report))
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / "summary.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (a.out / "summary.json").open("x", encoding="utf-8") as f:
        f.write(raw)
    print(f"{len(inputs)} cases, {len(tasks)} unique exports, {len(pairs)} extra contrasts",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "manifest", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
