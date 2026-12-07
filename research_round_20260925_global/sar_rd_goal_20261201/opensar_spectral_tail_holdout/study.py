"""Controlled training and frozen low-false-positive replay on actual OpenSAR RD crops."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SPECTRAL = PUBLIC / "rd_disjoint_spectral_rank"
INTAKE = PUBLIC / "opensar_2228_targeted_intake"
sys.path.insert(0, str(INTAKE))
import frozen_study as source
from geojoin import load_join

PROTOCOL_SHA = "c53a21624052e05e7311d2b948366e5ded51c2b3563a1e43db5e4696d06e7b72"
MODES = ("brightness", "average", "zero")
BUDGETS = (0, 5, 10)
CHECKPOINTS = (103, 300)


def weighted_groups(rows, role):
    grouped = defaultdict(list)
    for index, (mother, swath, label, _) in enumerate(rows):
        if label == role:
            grouped[(mother, swath)].append(index)
    return [np.asarray(values, dtype=int) for values in grouped.values()]


def positive_weights(rows):
    groups = weighted_groups(rows, 1)
    mothers = Counter(rows[g[0]][0] for g in groups)
    weights = np.zeros(len(rows))
    for group in groups:
        mother = rows[group[0]][0]
        weights[group] = 1 / (len(mothers) * mothers[mother] * len(group))
    return weights


def rank_train(rows, mode, arm):
    raw = np.vstack([row[3][mode] for row in rows])
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std < 1e-8] = 1
    x = (raw - mean) / std
    positive = positive_weights(rows)
    mask = positive > 0
    xp = x[mask]
    wp = positive[mask]
    negatives = weighted_groups(rows, 0)
    theta = np.zeros(x.shape[1])
    first = np.zeros_like(theta)
    second = np.zeros_like(theta)
    rng = np.random.default_rng(20261207)
    snapshots = {}
    audit = {}
    for step in range(1, CHECKPOINTS[-1] + 1):
        scores = x @ theta
        pos_scores = scores[mask]
        grad = 0.025 * theta
        objective = 0.0125 * float(theta @ theta)
        slots = 0
        for group in negatives:
            slots_in_group = (len(group) + 3) // 4
            if arm == "tail":
                group = group[np.argsort(-scores[group], kind="stable")[:slots_in_group]]
            elif arm == "random":
                group = np.sort(rng.choice(group, size=slots_in_group, replace=False))
            slots += len(group)
            delta = scores[group][None, :] - pos_scores[:, None]
            weight = wp / (len(group) * len(negatives))
            residual = expit(delta) * weight[:, None]
            grad += residual.sum(axis=0) @ x[group] - residual.sum(axis=1) @ xp
            objective += np.sum(np.logaddexp(0, delta) * weight[:, None])
        if step == 1 or step in CHECKPOINTS:
            audit[str(step)] = {"preupdate_objective": float(objective), "backprop_negative_slots": slots}
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        theta -= .025 * (first / (1 - .9**step)) / (np.sqrt(second / (1 - .999**step)) + 1e-8)
        if step in CHECKPOINTS:
            snapshots[step] = theta.copy()
    return {
        step: (lambda a, w=w: ((a - mean) / std) @ w,
               sha256(np.r_[mean, std, w].astype("<f8").tobytes()).hexdigest())
        for step, w in snapshots.items()
    }, {"positive_mothers": len({rows[g[0]][0] for g in weighted_groups(rows, 1)}),
        "negative_swath_groups": len(negatives), "effective_rank": int(np.linalg.matrix_rank(x, tol=1e-8)),
        "checkpoints": audit}


def counts(y, s, cut):
    ship = y == 1
    pred = s >= cut
    tp = int(np.sum(ship & pred))
    fp = int(np.sum(~ship & pred))
    ps, ns = int(ship.sum()), int((~ship).sum())
    return {"tp": tp, "fp": fp, "ships": ps, "explicit_nonships": ns,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / ps if ps else None,
            "explicit_fpr": fp / ns if ns else None}


def group_values(y, s, mothers):
    return {g: (y[mothers == g], s[mothers == g]) for g in sorted(set(mothers))}


def lock_threshold(y, s, mothers):
    groups = group_values(y, s, mothers)
    result = {}
    for budget in BUDGETS:
        boundaries = []
        for label, scores in groups.values():
            negative = np.sort(scores[label == 0])[::-1]
            allowance = len(negative) * budget // 100
            if not len(negative):
                raise ValueError("Each calibration parent needs verified negative objects")
            boundaries.append(np.nextafter(negative[allowance], np.inf))
        result[f"fpr{budget}"] = float(max(boundaries))
    joint = []
    for cut in np.unique(s):
        stats = [counts(l, v, cut) for l, v in groups.values()]
        if all(a["tp"] * 5 >= 4 * a["ships"] and a["tp"] >= 9 * a["fp"] for a in stats):
            joint.append((sum(a["tp"] for a in stats), float(cut)))
    result["joint90_80"] = max(joint)[1] if joint else None
    return result


def evaluate(y, s, locks):
    data = {name: counts(y, s, cut) if cut is not None else None for name, cut in locks.items()}
    if len(set(y)) < 2:
        return {"locked": data, "auc": None, "partial_auc_fpr5": None, "posthoc": None}
    low, high = s[y == 0], s[y == 1]
    required = (4 * len(high) + 4) // 5
    post = {"fpr" + str(b): counts(y, s, np.nextafter(np.sort(low)[::-1][len(low)*b//100], np.inf))
            for b in BUDGETS}
    post["recall80"] = counts(y, s, np.sort(high)[-required])
    return {"locked": data, "auc": float(roc_auc_score(y, s)),
            "partial_auc_fpr5": float(roc_auc_score(y, s, max_fpr=.05)), "posthoc": post}


def fit(ref, rows):
    models = {}
    ledger = {}
    original = json.loads((SPECTRAL / "lock.json").read_bytes())
    for mode in MODES:
        weights, predict = ref["fit"](rows, mode)
        digest = sha256(weights.astype("<f8").tobytes()).hexdigest()
        old = original["model"][mode]
        if digest != old["model_parameters_sha256"]:
            raise ValueError("Original fitted model changed")
        key = f"{mode}_legacy"
        models[key] = mode, predict, digest
        ledger[key] = {"legacy_threshold": old["threshold"]}
    for mode in ("average", "zero"):
        for arm in ("all", "random", "tail"):
            snapshots, audit = rank_train(rows, mode, arm)
            base = f"{mode}_{arm}"
            ledger[base] = audit
            for step, (predict, digest) in snapshots.items():
                models[f"{base}_{step}"] = mode, predict, digest
    return models, ledger


def infer(model, features):
    mode, predict, _ = model
    return predict(np.vstack([row[mode] for row in features])) if features else np.array([], dtype=float)


def prep(project, data):
    if sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("Protocol changed")
    ref = runpy.run_path(str(SPECTRAL / "study.py"))
    train, _ = ref["training"](project, data)
    val, _ = ref["validation"](project)
    train_parents, val_parents = ({row[0] for row in samples} for samples in (train, val))
    if (train_parents & val_parents or len(train_parents) != 10 or len(val_parents) != 2
            or Counter(row[2] for row in train) != {0: 86, 1: 265}
            or Counter(row[2] for row in val) != {0: 111, 1: 87}
            or set(source.study.SCENES) & {p[-4:] for p in train_parents | val_parents}):
        raise ValueError("The declared author split and calibration do not match the source")
    models, train_audit = fit(ref, train)
    val_mothers = np.array([row[0][-4:] for row in val])
    val_y = np.array([row[2] for row in val])
    features = [row[3] for row in val]
    calibration = {}
    for name, model in models.items():
        score = infer(model, features)
        locks = lock_threshold(val_y, score, val_mothers)
        if "legacy" in name:
            locks["original_foldout_recall80"] = train_audit[name]["legacy_threshold"]
        calibration[name] = {"model_sha256": model[2], "thresholds": locks,
                             "validation": {g: evaluate(y, s, locks)
                                            for g, (y, s) in group_values(val_y, score, val_mothers).items()}}
    proof = {"protocol_sha256": PROTOCOL_SHA, "training_audit": train_audit, "calibration": calibration,
             "train_mothers": len(train_parents), "calibration_mothers": sorted(p[-4:] for p in val_parents),
             "fit_counts": {"ship": 265, "explicit_nonship": 86}, "validation_counts": {"ship": 87, "explicit_nonship": 111},
             "new_fit_arms": 6, "updates_per_arm": 300, "test_training_updates": 0, "formal_scored_water_km2": 0}
    return ref, models, proof


def test(ref, models, validation):
    frozen = runpy.run_path(
        str(PUBLIC / "opensar_test_frozen_spectral_readout" / "study.py"))
    prior = json.loads((INTAKE / "frozen_receipt.json").read_bytes())
    label_file, label_receipt = source.study.COMMON["fetch"]("test_labels.tar.zst", source.study.COMMON["LABEL_BYTES"])
    if label_receipt != prior["source_labels"]:
        raise ValueError("Test metadata changed")
    labels = source.study.COMMON["read_labels"](label_file)
    join = load_join(source.study.input_csv(), test_labels=labels)
    print("Calibration frozen and verified, beginning independent archive replay", flush=True)
    url = prior["source_url"]
    transport = source.RangedDownload(url, source.study.LIMIT)
    stream = source.study.CheckedPrefix(transport, source.study.LIMIT)
    stream.deadline = transport.deadline
    try:
        picked, _, decoded, count, expected, stop = source.collect(frozen, stream, labels, join)
    finally:
        transport.close()
    proof = stream.proof()
    decoded = {scene: {str(swath): total for swath, total in groups.items()}
               for scene, groups in decoded.items()}
    intact = (count == expected == prior["expected_crops"] and decoded == prior["decoded"]
              and proof["prefix_sha256"] == prior["prefix_sha256"]
              and proof["actual_compressed_bytes"] == prior["actual_compressed_bytes"])
    test_scores = {}
    for scene, areas in picked.items():
        test_scores[scene] = {}
        for area, choices in areas.items():
            items = list(choices.values())
            labels = np.array([row[1] for row in items], dtype=int)
            test_scores[scene][area] = {}
            for center in (0, 1):
                feats = [ref["feature_sets"](row[3][center:center+128], 0.) for row in items]
                out = {}
                for name, model in models.items():
                    ks = validation["calibration"][name]["thresholds"]
                    packet = evaluate(labels, infer(model, feats), ks)
                    if intact and name.endswith("_legacy"):
                        baseline = name.removesuffix("_legacy")
                        actual = packet["locked"]["original_foldout_recall80"]
                        old = prior["local_scores"][scene][area][str(center)][baseline]["score"]
                        if any(actual[key] != old[key] for key in ("tp", "fp", "ships", "explicit_nonships")):
                            raise ValueError("Previous frozen baseline failed to reproduce")
                    out[name] = packet
                test_scores[scene][area][str(center)] = out
    return validation | proof | {"full_prior_stream_reproduced": intact, "decoded": decoded, "eligible_crop_target": expected,
                    "decoded_crop_count": count, "stop": stop, "range_requests": transport.ranges_opened,
                    "range_retries": transport.retries, "source_labels": label_receipt, "test": test_scores}


def save(path, result, *, compact=False):
    layout = {"separators": (",", ":")} if compact else {"indent": 2}
    path.write_text(json.dumps(result, sort_keys=True, allow_nan=False, **layout) + "\n",
                    encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("project", "data", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--calibration-lock", type=Path)
    args = parser.parse_args()
    ref, models, validation = prep(args.project, args.data)
    if args.calibrate_only:
        save(args.output, validation)
        print("Trained six equal-budget arms and locked all thresholds from author validation", flush=True)
    else:
        if args.calibration_lock is None or json.loads(args.calibration_lock.read_bytes()) != validation:
            raise ValueError("Persist and verify existing calibration before reading held-out data")
        report = test(ref, models, validation)
        save(args.output, {"calibration_sha256": sha256(args.calibration_lock.read_bytes()).hexdigest()} | report, compact=True)
        print(json.dumps({k: report[k] for k in ("decoded", "stop", "full_prior_stream_reproduced")}), flush=True)
