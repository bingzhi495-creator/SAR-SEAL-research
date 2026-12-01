"""Pool locked workpoints, retain identity losses, and quantify label-informed tradeoff bounds."""
from collections import Counter
from itertools import groupby
from math import ceil, floor

from replay import DAYS, HEAT, OLD, ROOT, OUT, LOCAL, one_cut, read, save
from score_ground import metrics
from cutoff_ceiling.compute import best, frontier, merge


def pooled_threshold(marks, target):
    hits = 0
    for value, group in groupby(sorted(marks, key=lambda r: -r[0]), key=lambda r: r[0]):
        hits += sum(row[1] == "tp" for row in group)
        if hits >= target:
            return value
    return None


def aggregate(rows, n, area):
    if rows[0] is None:
        assert all(v is None for v in rows)
        return None
    cut = rows[0]["threshold"]
    assert all(v["threshold"] == cut for v in rows)
    out = dict(threshold=cut)
    for rule in ("before", "after"):
        counts = sum((Counter(r[rule]["breakdown"]) for r in rows), Counter())
        out[rule] = metrics(counts, n, area, cut)
    out["original_ships_lost"] = sum(r["original_ships_lost"] for r in rows)
    out["new_ships_gained"] = sum(r["new_ships_gained"] for r in rows)
    out["directly_removed_previously_retained"] = sum(
        (Counter(r["directly_removed_previously_retained"]) for r in rows), Counter())
    assert out["after"][
        "tp"] == out["before"]["tp"] - out["original_ships_lost"] + out["new_ships_gained"]
    return out


def evaluate_cut(marks, c, n, area):
    if c is None:
        return None
    per = []
    for day, data in zip(DAYS, marks):
        old, new = data["before"], data["after"]
        flags = {row[3]: row[4] for row in old}
        n0, area0 = read(OUT / (day + ".json"))["references"]["ship"], read(
            OUT / (day + ".json"))["area_km2"]
        per.append(one_cut(old, new, flags, c, n0, area0))
    return aggregate(per, n, area)


def main():
    days = [read(OUT / (d + ".json")) for d in DAYS]
    area = sum(r["area_km2"] for r in days)
    n = sum(r["references"]["ship"] for r in days)
    target, cap = ceil(.8 * n), floor(area / 1000)
    assert (n, target, cap) == (324, 260, 6)
    locked = {}
    comparison = {}
    frontiers = {s: {d: {} for d in DAYS} for s in ("before", "after")}
    ref = read(ROOT / "unlabelled_cutoff/result.json")["later"]["retrospective_single_threshold"]
    for model in HEAT + OLD:
        allmarks = [read(LOCAL / f"{d}_{model}.json") for d in DAYS]
        out = {}
        for state in ("before", "after"):
            dayrows = [[(r[0], r[1]) for r in m[state]] for m in allmarks]
            flat = sum(dayrows, [])
            independent = {0: 0}
            for d, marks in zip(DAYS, dayrows):
                frontiers[state][d][model] = frontier(marks)
                independent = merge(independent, frontiers[state][d][model])
            common = best(frontier(flat), n, cap)
            out[state] = dict(common_cut=common, independent_cuts=best(independent, n, cap))
            if model in HEAT:
                c = pooled_threshold(flat, target)
                at = evaluate_cut(allmarks, c, n, area)
                out[state]["at_common_260_threshold_paired"] = at
                if at:
                    assert at[state]["tp"] == common["tp_at_minimum_fp"] and at[state][
                        "fp"] == common["minimum_fp_at_80pct"]
                    if state == "before" and model in ref:
                        expected = ref[model]["at_least_80_percent"]
                        assert all(at[state][k] == expected[k] for k in at[state])
        comparison[model] = out
        if model not in HEAT:
            continue
        locked[model] = {}
        for p in ("rd_calibrated", "unlabelled_counts"):
            items = [r["models"][model][p] for r in days]
            locked[model][p] = None if items[0] is None else {
                k: aggregate([v[k] for v in items], n, area)
                for k in items[0]
            }
    envelopes = {}
    for state, per_day in frontiers.items():
        source = read(ROOT / "cutoff_ceiling" /
                      ("bounds.json" if state == "before" else "history_bounds.json"))["ne"]
        for m in OLD:
            assert source["models"][m] == comparison[m][state]
        envelopes[state] = {}
        for key, models in (("prior_five", OLD), ("two_students", ("aligned", "mismatched")),
                            ("four_heatmaps", HEAT), ("all_nine", OLD + HEAT)):
            pooled = {0: 0}
            for day in DAYS:
                by_hits = {}
                for m in models:
                    for hit, fp in per_day[day][m].items():
                        by_hits[hit] = min(fp, by_hits.get(hit, float("inf")))
                pooled = merge(pooled, by_hits)
            envelopes[state][key] = best(pooled, n, cap)
        assert envelopes[state]["prior_five"] == source["any_of_five_models_and_any_cut_each_date"]
    save(
        OUT / "pooled.json",
        dict(area_km2=area,
             ships=n,
             min_required_tp=target,
             max_allowed_fp=cap,
             historical_screen_area_km2=sum(r["historical_screen_area_km2"] for r in days),
             covered_reference_counts=sum((Counter(r["references_in_screen"]) for r in days),
                                          Counter()),
             locked=locked))
    save(
        OUT / "retrospective.json",
        dict(
            common_threshold_and_per_date_threshold_oracles=comparison,
            best_model_and_threshold_each_date=envelopes,
            scope=
            "Oracle uses current benchmark labels. Tied scores kept together. Older five-model oracles replayed exactly."
        ))


if __name__ == "__main__":
    main()
