"""Change only the accounting of fixed post-match roles on existing development detections."""
from bisect import bisect_right
from collections import Counter
from itertools import groupby, product
import json
from pathlib import Path


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
PREVIOUS = ROOT / "student_revisit"
DAYS = ("20200724", "20200824", "20200910")
STUDENTS = ("aligned", "mismatched")
HEAT = ("unadapted", *STUDENTS, "rd_supervised")
BOX = ("focused_vh", "vh", "vv", "dual", "paired")
MODELS = BOX + HEAT
STATES = ("before", "after")
CASES = ("A", "B", "C")
TARGET, CAP, SHIPS = 260, 6, 324
ROLES = {"tp", "explicit_nonship", "duplicate", "unmatched", "ignored"}


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def penalties(counts):
    known = counts.get("explicit_nonship", 0)
    with_duplicates = known + counts.get("duplicate", 0)
    return {"A": with_duplicates + counts.get("unmatched", 0), "B": with_duplicates, "C": known}


def preview(counts):
    return {"tp": counts.get("tp", 0), "penalties": penalties(counts), "roles": dict(counts)}


def thresholds(day, model, official):
    if model in HEAT:
        entry = official["heat"][day]["models"][model]
        base = official["revisit"][day]["models"][model]["unlabelled_counts"]
        counts = {k: p["before"] if p else None for k, p in base.items()} if base else None
        return {"focused": entry["focused_thresholds"], "rd": entry["rd_thresholds"],
                "unlabelled_counts": counts}
    if model == "focused_vh":
        points = official["box0"]["dates"][day]["ne"]["working_points"]
    else:
        points = official["polar"]["ne"]["by_date"][day]["models"][model]["workpoints"]
    return {"rd": points}


def fixed_counts(marks, expected, state):
    output = {}
    for rule, points in expected.items():
        output[rule] = None if points is None else {}
        for tier, original in (points or {}).items():
            if original is None:
                output[rule][tier] = None
                continue
            cut = original["threshold"]
            counts = Counter(role for score, role in marks if score >= cut)
            if state == "before":
                assert counts == Counter(original["breakdown"])
                assert penalties(counts)["A"] == original["fp"]
            output[rule][tier] = {"threshold": cut, **preview(counts)}
    return output


def pool_fixed(rows):
    out = {}
    for rule, points in rows[0].items():
        out[rule] = None if points is None else {}
        for tier, point in (points or {}).items():
            daily = [day[rule][tier] for day in rows]
            if point is None:
                assert all(item is None for item in daily)
                out[rule][tier] = None
                continue
            assert all(item["threshold"] == point["threshold"] for item in daily)
            totals = sum((Counter(item["roles"]) for item in daily), Counter())
            out[rule][tier] = {"threshold": point["threshold"], **preview(totals)}
    return out


def tradeoffs(marks):
    # For fixed labels all three penalties are monotone at a decreasing threshold.
    # Keep the first cutoff at every new attained TP count, including full tied groups.
    first = {0: {"threshold": None, **preview({})}}
    counts = Counter()
    for score, tied in groupby(sorted(marks, reverse=True), key=lambda row: row[0]):
        counts.update(role for _, role in tied)
        hits = counts["tp"]
        if hits not in first:
            first[hits] = {"threshold": score, **preview(counts)}
    return first


def merge_days(day_frontiers):
    # Dynamic programming retains the lowest sum of penalties at every attainable sum of hits.
    totals = {0: (0, ())}
    for choices in day_frontiers:
        following = {}
        for previous_hits, (previous_cost, previous_path) in totals.items():
            for hits, (cost, witness) in choices.items():
                key = previous_hits + hits
                next_cost = previous_cost + cost
                if key not in following or next_cost < following[key][0]:
                    following[key] = (next_cost, previous_path + (witness,))
        totals = following
    return totals


def endpoints(frontier):
    low_cost = min(((cost, hits, path) for hits, (cost, path) in frontier.items() if hits >= TARGET),
                   default=None)
    max_hits = max((hits, -cost, path) for hits, (cost, path) in frontier.items()
                   if cost <= CAP and hits >= 9 * cost)
    def result(hits, cost, path):
        return {"tp": hits, "penalty": cost, "choices": path}
    return {"min_penalty_at_required_recall":
            result(low_cost[1], low_cost[0], low_cost[2]) if low_cost else None,
            "max_hits_at_precision_and_area_budgets": result(max_hits[0], -max_hits[1], max_hits[2])}


def envelope(tables, models, case):
    by_day = []
    for day in DAYS:
        choices = {}
        for model in models:
            for hits, point in tables[day][model].items():
                cost = point["penalties"][case]
                if hits not in choices or cost < choices[hits][0]:
                    witness = {"date": day, "model": model, **point}
                    choices[hits] = (cost, witness)
        by_day.append(choices)
    return endpoints(merge_days(by_day))


def check_previous(result, reference):
    low = result["min_penalty_at_required_recall"]
    high = result["max_hits_at_precision_and_area_budgets"]
    assert (low["tp"], low["penalty"]) == (reference["tp_at_minimum_fp"], reference["minimum_fp_at_80pct"])
    assert (high["tp"], high["penalty"]) == (reference["max_tp_with_both_budgets"], reference["fp_at_maximum"])


def audit_penalty_order(case_results):
    low = [case_results[k]["min_penalty_at_required_recall"]["penalty"] for k in CASES]
    high = [case_results[k]["max_hits_at_precision_and_area_budgets"]["tp"] for k in CASES]
    assert low == sorted(low, reverse=True) and high == sorted(high)
    for case, summary in case_results.items():
        for point in summary.values():
            assert sum(p["tp"] for p in point["choices"]) == point["tp"]
            assert sum(p["penalties"][case] for p in point["choices"]) == point["penalty"]


def exhaustive_check(state, expected):
    """Rebuild curves by role-wise binary search, then directly enumerate all three dates."""
    costs = {case: [] for case in CASES}
    for day in DAYS:
        daily = {case: {0: 0} for case in CASES}
        for model in MODELS:
            raw = load(PREVIOUS / "private" / f"{day}_{model}.json")[state]
            by_role = {role: sorted(-r[0] for r in raw if r[1] == role) for role in ROLES}
            # Non-TP-only groups cannot improve either endpoint because all costs are nonnegative.
            for cut in set(by_role["tp"]):
                hits = bisect_right(by_role["tp"], cut)
                known = bisect_right(by_role["explicit_nonship"], cut)
                repeated = bisect_right(by_role["duplicate"], cut)
                unknown = bisect_right(by_role["unmatched"], cut)
                for case, charge in zip(CASES, (known + repeated + unknown, known + repeated, known)):
                    daily[case][hits] = min(daily[case].get(hits, float("inf")), charge)
        for case in CASES:
            costs[case].append(daily[case].items())
    for case, dates in costs.items():
        least, most = float("inf"), 0
        for (hits0, cost0), (hits1, cost1), (hits2, cost2) in product(*dates):
            hits, cost = hits0 + hits1 + hits2, cost0 + cost1 + cost2
            if hits >= TARGET and cost < least:
                least = cost
            if cost <= CAP and hits >= 9 * cost and hits > most:
                most = hits
        assert least == expected[case]["min_penalty_at_required_recall"]["penalty"]
        assert most == expected[case]["max_hits_at_precision_and_area_budgets"]["tp"]


def main():
    official = {
        "heat": {d: load(ROOT / "unsupervised_heatmap_bridge" / f"score_{d}.json") for d in DAYS},
        "revisit": {d: load(PREVIOUS / f"{d}.json") for d in DAYS},
        "box0": load(ROOT / "later_acquisitions/scores.json"),
        "polar": load(ROOT / "later_polar_transfer/results.json"),
    }
    prior = load(PREVIOUS / "retrospective.json")
    population = sum(item["references"]["ship"] for item in official["revisit"].values())
    area = sum(item["area_km2"] for item in official["revisit"].values())
    assert population == SHIPS and int(area / 1000) == CAP
    latest = {}
    all_fixed = {}
    for state in STATES:
        per_date = {day: {} for day in DAYS}
        fixed_days = {day: {} for day in DAYS}
        combined = {}
        for model in MODELS:
            combined_rows = []
            for day in DAYS:
                raw = load(PREVIOUS / "private" / f"{day}_{model}.json")[state]
                marks = [(r[0], r[1]) for r in raw]
                assert all(role in ROLES for _, role in marks)
                assert sum(role == "tp" for _, role in marks) <= official["revisit"][day]["references"]["ship"]
                combined_rows.extend(marks)
                per_date[day][model] = tradeoffs(marks)
                fixed_days[day][model] = fixed_counts(marks, thresholds(day, model, official), state)
            curve = tradeoffs(combined_rows)
            common = {}
            for case in CASES:
                single = {hits: (p["penalties"][case], ({"model": model, **p},)) for hits,p in curve.items()}
                common[case] = endpoints(single)
            audit_penalty_order(common)
            individual = {c: envelope(per_date, (model,), c) for c in CASES}
            audit_penalty_order(individual)
            ref = prior["common_threshold_and_per_date_threshold_oracles"][model][state]
            check_previous(common["A"], ref["common_cut"])
            check_previous(individual["A"], ref["independent_cuts"])
            combined[model] = {"common_cut": common, "per_day_cut": individual}
        fixed = {m: pool_fixed([fixed_days[day][m] for day in DAYS]) for m in MODELS}
        any_model = {c: envelope(per_date, MODELS, c) for c in CASES}
        audit_penalty_order(any_model)
        check_previous(any_model["A"], prior["best_model_and_threshold_each_date"][state]["all_nine"])
        exhaustive_check(state, any_model)
        latest[state] = {"one_model": combined, "any_of_nine_each_day": any_model}
        all_fixed[state] = {"combined": fixed, "days": fixed_days}
    assert latest["after"]["any_of_nine_each_day"]["A"]["min_penalty_at_required_recall"]["penalty"] == 236
    assert latest["after"]["any_of_nine_each_day"]["A"]["max_hits_at_precision_and_area_budgets"]["tp"] == 87
    save("fixed.json", all_fixed)
    save("bounds.json", {"area_km2": area, "known_ship_references": population, "min_tp": TARGET,
                          "max_penalty": CAP, "states": latest})


if __name__ == "__main__":
    main()
