"""Evaluate fail-closed native RD review with a fixed per-acquisition attempt budget."""
import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_vh_parent_mask"))
from parent_mask import (neighbors, fit, fit_version, readings, normalized, penalties, STEPS, BATCH, SEEDS)

BUDGETS = {"0.5": (1, 2), "1": (1, 1), "1.5": (3, 2), "2": (2, 1), "3": (3, 1), "4": (4, 1)}
SWEEP = (0., .125, .25, .5, 1., 2.)
METHODS = ("rank_after_validity", "native_guard", "score_only")
ARMS = {"native_guard": ("july_only", "real"), "score_only": ("july_only", "score")}
FILES = ("lock.json", "results.json")


def order_calls(calls):
    return np.lexsort((calls[:, 2], calls[:, 1], -calls[:, 0]))


def take_attempts(base_count, scale):
    numerator, denominator = scale
    return (base_count * numerator + denominator - 1) // denominator


def score_reviewed(calls, available, penalty, count, width):
    selected = available[:count]
    rows = calls[:count][selected].copy()
    rows[:, 0] -= width * penalty[:count][selected]
    return rows


def prepare(r, guard, project, data, original_frames, base_cut, fitted):
    models, center, spread, _ = fitted
    records = {}
    for day, (graph, sources, _) in original_frames.items():
        raw = r.engine.original(data, day, "full")
        base = sources["stacked"]
        np.testing.assert_array_equal(raw[:, 1:], base[:, 1:])
        base_count = int(np.count_nonzero(base[:, 0] >= base_cut))
        maximum = take_attempts(base_count, BUDGETS["4"])
        order = order_calls(base)[:maximum]
        calls = base[order]
        _, parent = readings(guard, r, project, data, day, raw[order])
        available = np.isfinite(parent).all(axis=1)
        if not available.any():
            raise ValueError("No actual native guard window within the largest budget.")
        measured = normalized(np.column_stack((raw[order[available], 0], parent[available])), center, spread)
        values = {"rank_after_validity": np.zeros(len(calls))}
        for name, (heads, _, _) in models.items():
            probability = np.zeros(len(calls))
            probability[available] = penalties(measured, heads, name == "score_only")
            values[name] = probability
        records[day] = (graph, base, calls, available, base_count, values)
        print(day, base_count, len(calls), int(available.sum()), flush=True)
    return records


def rank(r, records, scale, method, width):
    by_day = {}
    for day, (graph, _, calls, supported, base_count, scores) in records.items():
        n = take_attempts(base_count, scale)
        by_day[day] = graph.mark(score_reviewed(calls, supported, scores[method], n, width))
    return r.engine.rank_inputs(by_day)


def capacity_report(records, scale, capacity):
    by_day = {}
    for day, (graph, _, calls, supported, base_n, _) in records.items():
        n = min(len(calls), take_attempts(base_n, scale))
        visible = supported[:n]
        by_day[day] = dict(inherited_high_count=base_n, review_attempts=n,
                           two_stage_support=int(visible.sum()),
                           optimistic_zero_extra_ship_limit=capacity(graph, calls[:n], visible))
    totals = {k: sum(v[k] for v in by_day.values()) for k in next(iter(by_day.values()))}
    return dict(**totals, by_day=by_day)


def classify_calibration(r, frames, references, area):
    api = r.engine.earlier_score
    result = {}
    for key, scale in BUDGETS.items():
        selected = {}
        for method in METHODS:
            trials = []
            for width in (0.,) if method == "rank_after_validity" else SWEEP:
                ranking = rank(r, frames, scale, method, width)
                thresholds = api.summarize(ranking, references, area)
                trials.append(dict(width=width, **{name: api.snapshot(ranking, thresholds[name], references, area)
                                  for name in ("cal_recall80", "cal_strict")}))
            recall = min((v for v in trials if v["cal_recall80"] is not None),
                         key=lambda v: (v["cal_recall80"]["fp"],
                                        v["cal_recall80"]["breakdown"].get("explicit_nonship", 0), v["width"]),
                         default=None)
            strict = min((v for v in trials if v["cal_strict"] is not None),
                         key=lambda v: (-v["cal_strict"]["tp"], v["cal_strict"]["fp"], v["width"]), default=None)
            selected[method] = dict(recall=recall, strict=strict, trials=trials)
        result[key] = selected
    return result


def replay(r, cfar, records, locked, refs, area):
    api = r.engine.earlier_score
    results = {}
    for key, scale in BUDGETS.items():
        row = {}
        for method, selected in locked[key].items():
            options = {}
            for label, threshold_key in (("recall", "cal_recall80"), ("strict", "cal_strict")):
                pick = selected[label]
                if pick is None:
                    options[label] = None
                    continue
                ranking = rank(r, records, scale, method, pick["width"])
                cutoff = pick[threshold_key]["threshold"]
                target = cfar.prefix_metrics(ranking, ceil(0.8 * refs))[1]
                best = api.summarize(ranking, refs, area)["area_precision90"]
                options[label] = dict(width=pick["width"], frozen=api.snapshot(ranking, cutoff, refs, area),
                                      same_132_retrospective=api.snapshot(ranking, target, refs, area),
                                      area_budget_precision90_retrospective=api.snapshot(ranking, best, refs, area))
            row[method] = options
        results[key] = row
    return results


def study(project, data, output):
    def calibrated(r, cfar, early, late, fixed_cut, _, _prior_fit, destination):
        guard = runpy.run_path(str(PUBLIC / "west_short_vh_guard_iq_prediction/guard_iq.py"))
        train, trained = fit(guard, r, project, data)
        learned = fit_version(train, 1, ARMS)
        heads, _, _, count = learned
        parameters = {name: sum(p.numel() for p in value[0][0].parameters()) for name, value in heads.items()}
        if set(parameters.values()) != {97} or count != 164:
            raise ValueError("The actual same-budget SAFE model fit did not match the preceding experiment.")
        very_old = json.loads((PUBLIC / "west_vh_parent_mask/lock.json").read_bytes())["training"]["models"]
        for name, model in heads.items():
            old_name = "parent_guard" if name == "native_guard" else "parent_score"
            if very_old[old_name]["losses"] != model[1] or very_old[old_name]["sample_slots_by_day"] != model[2]:
                raise ValueError("The earlier published three-seed fits did not exactly reproduce.")
        trained = dict(parent_vh_cohorts=trained, fit_examples=count, param_by_arm=parameters,
                       seed_order=SEEDS, batch=BATCH, updates_per_seed=STEPS,
                       previous_vh_fits_reproduced=True)
        train_views = prepare(r, guard, project, data, early, fixed_cut, learned)
        early_refs, early_area = r.engine.EXPECTED_TRAIN_AND_LOCK
        m = guard["BASE"].capacity
        locks = classify_calibration(r, train_views, early_refs, early_area)
        output_lock = destination / "lock.json"
        r.engine.save(output_lock, dict(
            protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
            early_refs=early_refs, early_area=early_area, parent_cut=fixed_cut,
            plans_rational=BUDGETS, calibration=locks, training=trained,
            early_support={tag: capacity_report(train_views, scale, m) for tag, scale in BUDGETS.items()},
            late_references_used_to_lock=False, formal_confirmation_scored=False,
        ))
        print("All review budgets locked using July calibration.", flush=True)
        old_late = late()
        old_ranked, _ = neighbors.confirm.ranked(r, old_late, "stacked", "baseline", 0., fixed_cut)
        area, n = r.engine.SCOPES["full"]
        reference = r.engine.earlier_score.snapshot(old_ranked, fixed_cut, n, area)
        if (reference["tp"], reference["fp"]) != (136, 538):
            raise ValueError("The inherited baseline changed.")
        test = prepare(r, guard, project, data, old_late, fixed_cut, learned)
        r.engine.save(destination / "results.json", dict(
            lock_sha256=sha256(output_lock.read_bytes()).hexdigest(),
            inherited_baseline=reference, total_ships=n, area_km2=area, area_extra_budget=int(area//1000),
            review_frontier={k: capacity_report(test, v, m) for k, v in BUDGETS.items()},
            methods=replay(r, cfar, test, locks, n, area), formal_confirmation_scored=False,
        ))
    neighbors.run(project, data, output, calibrate_followup=calibrated)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if not a.verify and any((HERE / n).exists() for n in FILES):
        raise FileExistsError("Existing review-budget anonymous summaries")
    with TemporaryDirectory(prefix="west_review_budget_", dir=a.data) as t:
        out = Path(t)
        study(a.project, a.data, out)
        if a.verify:
            proof = {}
            for name in FILES:
                observed = (out / name).read_bytes()
                if observed != (HERE / name).read_bytes():
                    raise ValueError(f"Independent replay differs in {name}")
                proof[name] = sha256(observed).hexdigest()
            (HERE / "verification.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf8")
        else:
            for name in FILES:
                (out / name).replace(HERE / name)


if __name__ == "__main__":
    main()
