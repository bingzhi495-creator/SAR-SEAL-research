"""Measure held-acquisition hard-pair corrections from focused SAR before choosing distillation."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score

from intake import enumerate_cohort, load_views

HERE = Path(__file__).resolve().parent
REFERENCE = runpy.run_path(str(HERE.parent / "rd_disjoint_spectral_rank" / "study.py"))
PROTOCOL_SHA = "14805bbdb7d60e7244906918b91fa5d9385203fa2e02adaac80233fb5f5a8701"
REPEATS = 127
MARGIN = .75
MODES = ("rd", "focused", "focused_brightness")


def focused_features(a):
    center = a[32:96, 8:25]
    outer = np.c_[a[:, :8], a[:, 25:]]
    floor = max(float(a.max()) * 1e-12, 1e-300)
    contrast = 10 * np.log10((np.quantile(center, (.9, .95, .99)) + floor)
                             / (np.median(outer) + floor))

    def width(values):
        power = values.sum()
        return float(power**2 / (values @ values)) if power > 0 else 0.

    near = a[56:72, 14:19]
    medium = a[48:80, 12:21]
    ratio = float(near.sum() / (center.sum() + floor))
    multi = [10*np.log10((region.mean() + floor)/(a.mean() + floor))
             for region in (near, medium, center)]
    return np.r_[contrast, width(center.sum(axis=0)), width(center.sum(axis=1)), ratio, multi]


def convert(pairs):
    rows = []
    for pair in pairs:
        raw, power = load_views(pair)
        focus = focused_features(power)
        rd = REFERENCE["feature_sets"](raw, 0.)["zero"]
        rows.append((pair.product, pair.swath, pair.role, {"rd": rd, "focused": focus,
                                                           "focused_brightness": focus[1:2]}))
    return rows


def train(rows):
    predictors = {}
    proof = {}
    for mode in MODES:
        weights, predict = REFERENCE["fit"](rows, mode)
        score = REFERENCE["score"](rows, mode, predict)
        scale = float(np.subtract(*np.quantile(score, [.75, .25])))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Cannot rank with a degenerate training score")
        predictors[mode] = predict, scale
        proof[mode] = {"sha256": sha256(weights.astype("<f8").tobytes()).hexdigest(), "fit_iqr": scale}
    return predictors, proof


def scored_rows(rows, fits):
    if not rows:
        return []
    scores = {mode: REFERENCE["score"](rows, mode, fn) / scale for mode, (fn, scale) in fits.items()}
    return [(product, swath, role, {mode: float(scores[mode][index]) for mode in MODES})
            for index, (product, swath, role, _) in enumerate(rows)]


def pairing(group, *, max_gap):
    ships = [i for i, row in enumerate(group) if row[2] == 1]
    nonships = [i for i, row in enumerate(group) if row[2] == 0]
    if not ships or not nonships:
        return []
    key = lambda i: group[i][3]["rd"]
    hard = sorted(nonships, key=lambda i: (-key(i), i))[:(len(nonships) + 1)//2]
    distances = np.abs(np.array([key(i) for i in ships])[:, None] - np.array([key(i) for i in hard]))
    if max_gap is not None:
        allowed = distances <= max_gap
    else:
        allowed = np.ones_like(distances, dtype=bool)
    if not allowed.any():
        return []
    # One unmatched edge costs more than all feasible edges combined; invalid edges cost more than dummies.
    costs = np.where(allowed, distances, 0.)
    unit = 1 + float(costs.max()) * len(ships)
    costs = np.where(allowed, costs, unit * (len(ships) + 1))
    cost = np.c_[costs, np.full((len(ships), len(ships)), unit)]
    row_id, col_id = linear_sum_assignment(cost)
    return [(ships[i], hard[j]) for i, j in zip(row_id, col_id, strict=True)
            if j < len(hard) and allowed[i, j]]


def measure(by_swath, *, restricted):
    by_group = []
    for k, group in sorted(by_swath.items()):
        pair = pairing(group, max_gap=MARGIN if restricted else None)
        if not pair:
            continue
        y = np.array([r[2] for r in group])
        score = {mode: np.array([r[3][mode] for r in group]) for mode in MODES}
        indices = np.array(pair, dtype=int)
        by_group.append((y, score, indices))
    summaries = {mode: Counter() for mode in MODES}
    corrections = Counter()
    baseline_differences = []
    for y, score, indices in by_group:
        a, b = indices.T
        differences = {k: s[a] - s[b] for k, s in score.items()}
        baseline = differences["rd"] > 0
        baseline_differences.extend(np.abs(differences["rd"]).tolist())
        for k, diff in differences.items():
            summaries[k].update(wins=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                                losses=int((diff < 0).sum()))
        teacher = differences["focused"] > 0
        corrections.update(gained=int((~baseline & teacher).sum()), lost=int((baseline & ~teacher).sum()))
    null = np.zeros(REPEATS, dtype=int)
    rng = np.random.default_rng(20261207)
    movable_pairs = 0
    for y, score, indices in by_group:
        a, b = indices.T
        source = score["focused"]
        grouped = [np.flatnonzero(y == role) for role in (0, 1)]
        movable_pairs += len(indices) if max(map(len, grouped)) > 1 else 0
        for draw in range(REPEATS):
            alt = source.copy()
            for cells in grouped:
                alt[cells] = rng.permutation(source[cells])
            null[draw] += int(np.sum(alt[a] > alt[b]))
    true = summaries["focused"]["wins"]
    pairs = sum(len(g[2]) for g in by_group)
    return {"pairs": pairs, "groups": len(by_group),
            "wins": {mode: {"wins": value["wins"], "ties": value["ties"], "losses": value["losses"]}
                     for mode, value in summaries.items()},
            "corrections": {"gained": corrections["gained"], "lost": corrections["lost"],
                            "net": corrections["gained"] - corrections["lost"]},
            "rd_absolute_margin_min_median_max_iqr": (np.quantile(baseline_differences, [0., .5, 1.]).tolist()
                                                       if pairs else None),
            "same_group_role_permutation": {"repetitions": REPEATS, "movable_pairs": movable_pairs,
                                            "wins_min_median_max": [int(null.min()), int(np.median(null)),
                                                                     int(null.max())] if pairs else None,
                                            "null_at_least_real": int((null >= true).sum()) if pairs else None}}


def report(rows):
    mothers = defaultdict(list)
    for r in rows:
        mothers[r[0]].append(r)
    aggregate = {}
    for product, values in sorted(mothers.items()):
        by_swath = defaultdict(list)
        for r in values:
            by_swath[r[1]].append(r)
        roles = np.array([r[2] for r in values], dtype=int)
        scores = {k: np.array([r[3][k] for r in values]) for k in MODES}
        rank = {}
        for mode in MODES:
            pools = [np.asarray([r[2] for r in g]) for g in by_swath.values()]
            gx = [np.asarray([r[3][mode] for r in g]) for g in by_swath.values()]
            rankings = [REFERENCE["rank_counts"](y, s) for y, s in zip(pools, gx, strict=True)]
            count, wins, ties = (sum(a[k] for a in rankings) for k in ("pairs", "wins", "ties"))
            rank[mode] = {
                "scene_auc": float(roc_auc_score(roles, scores[mode])) if len(set(roles)) == 2 else None,
                "scene_standardized_pauc_5": (float(roc_auc_score(roles, scores[mode], max_fpr=.05))
                                               if len(set(roles)) == 2 else None),
                "within_swath_pairs": count,
                "within_swath_auc": (wins + .5 * ties)/count if count else None}
        aggregate[product[-4:]] = {
            "ships": int((roles == 1).sum()), "explicit_nonships": int((roles == 0).sum()),
            "hard_near": measure(by_swath, restricted=True),
            "hard_without_margin": measure(by_swath, restricted=False), "rank": rank}
    return aggregate


def run(project, data):
    if sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("Predeclared protocol changed")
    cohort = enumerate_cohort(project, data)
    original, validation = convert(cohort.train), convert(cohort.val)
    fit_mothers = {r[0] for r in original}
    val_mothers = {r[0] for r in validation}
    if fit_mothers & val_mothers or len(fit_mothers) < 2:
        raise ValueError("A full mother product leaked between splits")
    train_fold_scores = []
    for product in sorted(fit_mothers):
        fit = [r for r in original if r[0] != product]
        held = [r for r in original if r[0] == product]
        predictors, _ = train(fit)
        train_fold_scores.extend(scored_rows(held, predictors))
    model, weights = train(original)
    val_scores = scored_rows(validation, model)
    outer = scored_rows(convert(cohort.val_strict), model)
    result = {"train_fold_out": report(train_fold_scores), "validation": report(val_scores),
              "validation_location_held_out": report(outer)}
    strict = result["validation_location_held_out"]
    gate = len(strict) == 2 and set(strict) == {p[-4:] for p in val_mothers}
    for side in strict.values():
        view = side["hard_near"]
        gate &= (view["pairs"] >= 8 and view["corrections"]["net"] > 0
                 and view["wins"]["focused"]["wins"] > view["same_group_role_permutation"]["wins_min_median_max"][1])
    proof = {"cohort": cohort.summary, "protocol_sha256": PROTOCOL_SHA, "final_source_models": weights,
             "checks": result, "selective_distillation_admission": bool(gate),
             "student_distillation_updates": 0, "formal_scored_water_km2": 0}
    return proof


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("project", "data", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    data = run(args.project, args.data)
    args.output.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                           encoding="utf-8", newline="\n")
    print(json.dumps(data["checks"]["validation_location_held_out"], sort_keys=True), flush=True)
