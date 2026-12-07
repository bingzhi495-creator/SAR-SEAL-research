"""Compare fixed-budget geographic IW3 negative exposure policies."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
GEO = runpy.run_path(str(PUBLIC / "opensar_iw3_geo_holdout/study.py"))
MODEL = runpy.run_path(str(PUBLIC / "opensar_cyclic_doppler/model.py"))
REFERENCE = GEO["REFERENCE"]
PROTOCOL = "d85a108f263e73c96f5c91ed9f67cce2d501bb26fdf74df1acddbda604c56eb9"
SEEDS = (271, 619, 907)
STEPS = 1130
BUDGETS = (1, 3, 5)
POWERS = {"equal_mother": 0.0, "sqrt_mother": 0.5, "equal_object": 1.0}
ARMS = ("original", *POWERS)
CLASSIC = ("brightness", "zero", "average")


def callback(signal, rate):
    maps, hand = MODEL["encode"](signal, rate)
    return {**hand, "map": maps}


def tensors(rows, mean, deviation):
    maps = torch.from_numpy(np.stack([row[3]["map"] for row in rows]))
    manual = np.stack([row[3]["zero"] for row in rows])
    return maps, torch.from_numpy(((manual - mean) / deviation).astype(np.float32))


def groups(rows, role):
    return [np.array([i for i, r in enumerate(rows) if r[0] == mother and r[2] == role], dtype=int)
            for mother in sorted({r[0] for r in rows if r[2] == role})]


def draw(group, rng, size):
    return [group[g][rng.integers(len(group[g]))] for g in rng.integers(len(group), size=size)]


def exposure_plans(old, added, seed):
    positive, negative, extra = groups(old, 1), groups(old, 0), groups(added, 0)
    size = np.array([len(g) for g in extra], dtype=np.float64)
    cdf = {name: np.cumsum(size ** power / np.sum(size ** power)) for name, power in POWERS.items()}
    shared = np.random.default_rng(seed)
    new = np.random.default_rng(seed + 7301)
    result = {name: [] for name in ARMS}
    for _ in range(STEPS):
        pos, neg = draw(positive, shared, 16), draw(negative, shared, 16)
        mother_u, object_u = new.random(8), new.random(8)
        result["original"].append(pos + neg)
        for name, edges in cdf.items():
            chosen = np.searchsorted(edges, mother_u, side="right")
            ids = [len(old) + extra[g][int(u * len(extra[g]))] for g, u in zip(chosen, object_u)]
            result[name].append(pos + neg[:8] + ids)
    batches = {name: np.array(indices) for name, indices in result.items()}
    for name in ARMS:
        if not np.array_equal(batches[name][:, :24], batches["original"][:, :24]):
            raise ValueError("Common positive or original negative slots changed")
    return batches


def digest(model):
    return sha256(b"".join(t.detach().numpy().astype("<f4").tobytes() for t in model.parameters())).hexdigest()


def exposure(rows, indices, old_count):
    totals = Counter(("added" if i >= old_count else "original_ship" if rows[i][2] else "original_nonship",
                      rows[i][0][-4:]) for i in indices.ravel())
    return {kind: {mother: count for (tag, mother), count in sorted(totals.items()) if kind == tag}
            for kind in ("original_ship", "original_nonship", "added")}


def fit(old, added, mean, deviation):
    rows = old + added
    x, hand = tensors(rows, mean, deviation)
    labels = torch.tensor([1.0] * 16 + [0.0] * 16)
    families = {name: [] for name in ARMS}
    training = {name: [] for name in ARMS}
    for seed in SEEDS:
        plans = exposure_plans(old, added, seed)
        starts = set()
        for name, indices in plans.items():
            torch.manual_seed(seed)
            model = MODEL["SpectrumHead"](True)
            count = sum(t.numel() for t in model.parameters())
            if count != 1258:
                raise ValueError("Unexpected architecture parameter budget")
            start = digest(model)
            starts.add(start)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS - 1, eta_min=.0001)
            for step, batch in enumerate(indices):
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(x[batch], hand[batch]), labels)
                loss.backward()
                optimizer.step()
                if step + 1 < STEPS:
                    schedule.step()
            families[name].append(model.eval())
            training[name].append({"seed": seed, "start_sha256": start, "fit_sha256": digest(model),
                                   "updates": STEPS, "parameters": count,
                                   "batch_index_sha256": sha256(indices.astype("<i4").tobytes()).hexdigest(),
                                   "slots_by_mother_and_origin": exposure(rows, indices, len(old)),
                                   "last_batch_loss": float(loss.detach())})
            print(f"Completed seed {seed}, {name}", flush=True)
        if len(starts) != 1:
            raise ValueError("Models did not share the same seed-specific initialization")
    return families, training


def score(rows, family, classic, mean, deviation):
    maps, hand = tensors(rows, mean, deviation)
    model_scores = {}
    with torch.inference_mode():
        for name, models in family.items():
            model_scores[name] = np.vstack([model(maps, hand).numpy().astype(np.float64) for model in models])
    for name, predict in classic.items():
        model_scores[name] = REFERENCE["score"](rows, name, predict)[None, :]
    return model_scores


def dump(path, obj):
    raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def calibration(project, data, locks_file):
    labels = GEO["val_labels"](project)
    geometry = GEO["spatial"](project, labels)
    intake = GEO["INTAKE"]["cohort"](project, data)
    hold = GEO["HOLD"]
    old = [r.features(callback) for r in intake.original if r.product[-4:] not in hold]
    added = [r.features(callback) for r in intake.added if r.product[-4:] not in hold]
    if Counter(r[2] for r in old) != {1: 190, 0: 79} or len(added) != 71 or any(r[1:3] != ("3", 0) for r in added):
        raise ValueError("Training roles or pinned cohort changed")
    reference_globals = GEO["calibration_rows"].__globals__["REFERENCE"]
    original = reference_globals["feature_sets"]
    try:
        reference_globals["feature_sets"] = callback
        val = GEO["calibration_rows"](project, labels)
    finally:
        reference_globals["feature_sets"] = original
    hand = np.stack([r[3]["zero"] for r in old])
    mean, deviation = hand.mean(axis=0), hand.std(axis=0)
    deviation[deviation < 1e-8] = 1.0
    classic = {name: predict for name in CLASSIC for _, predict in (REFERENCE["fit"](old, name),)}
    family, training = fit(old, added, mean, deviation)
    state = family, classic, mean, deviation
    validation = score(val, *state)
    y = np.array([r[2] == 1 for r in val])
    mothers = np.array([r[0][-4:] for r in val])
    levels = {}
    for name, values in validation.items():
        adjusted = values.mean(axis=0)
        cuts = {str(k): GEO["lock"](y, adjusted, mothers, k) for k in BUDGETS}
        by_parent = {m: {b: GEO["summarize"](y[mothers == m], adjusted[mothers == m], cut)
                         for b, cut in cuts.items()} for m in sorted(set(mothers))}
        levels[name] = {"thresholds": cuts, "per_validation_mother": by_parent}
    record = {"protocol_sha256": PROTOCOL, "training": training, "thresholds": levels,
              "source_geometry": geometry, "training_counts": {"ship": 190, "old_nonship": 79, "new_nonship": 71},
              "training_mothers": sorted({r[0][-4:] for r in old}),
              "new_by_mother": dict(Counter(r[0][-4:] for r in added)),
              "validation": {"ships": int(y.sum()), "nonships": int((~y).sum()), "IW3_nonships": 0},
              "validation_archive_sha256": GEO["VAL_SHA"], "holds_scored_before_calibration_write": False}
    signature = dump(locks_file, record)
    print(f"Validation thresholds written and fixed at {signature}", flush=True)
    return state, levels, signature, intake


def outcome(values, y, cuts):
    summary = {k: GEO["summarize"](y, values, v) for k, v in cuts.items()}
    need = (4 * int(y.sum()) + 4) // 5
    r80 = np.sort(values[y])[-need]
    return {"locked": summary, "partial_auc_fpr5": float(roc_auc_score(y, values, max_fpr=.05)),
            "posthoc_recall80": GEO["summarize"](y, values, r80)}


def evaluate(state, levels, signature, intake):
    result = {}
    for mother in sorted(GEO["HOLD"]):
        complete = [r for r in intake.original + intake.added if r.product.endswith(mother) and r.both_centers_observed]
        result[mother] = {}
        for swath in ("all", "IW3"):
            scoped = [r for r in complete if swath == "all" or r.swath == "3"]
            result[mother][swath] = {}
            for shift in (0, 1):
                rows = [r.features(callback, shift) for r in scoped]
                y = np.array([r[2] == 1 for r in rows])
                all_scores = score(rows, *state)
                reference = all_scores["original"].mean(axis=0)
                for_arm = {}
                for name, scores in all_scores.items():
                    cuts = levels[name]["thresholds"]
                    aggregate = scores.mean(axis=0)
                    item = outcome(aggregate, y, cuts)
                    item["paired_change_vs_original_fpr5"] = GEO["changes"](
                        y, reference >= levels["original"]["thresholds"]["5"], aggregate >= cuts["5"])
                    if name in ARMS:
                        item["seed_pauc_fpr5"] = {str(seed): float(roc_auc_score(y, values, max_fpr=.05))
                                                   for seed, values in zip(SEEDS, scores, strict=True)}
                    for_arm[name] = item
                result[mother][swath][str(shift)] = for_arm
    return {"calibration_sha256": signature, "network_bytes": 0, "author_test_accessed": False,
            "test_training_updates": 0, "formal_scored_water_km2": 0, "results": result}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest() != PROTOCOL:
        raise ValueError("Protocol SHA-256 differs from its registered version")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    state, levels, signature, manifest = calibration(args.project, args.data, args.output / "calibration.json")
    dump(args.output / "receipt.json", evaluate(state, levels, signature, manifest))
