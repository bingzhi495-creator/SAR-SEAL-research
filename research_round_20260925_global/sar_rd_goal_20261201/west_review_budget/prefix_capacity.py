"""Exact review-attempt lower bounds on the observed inherited-high roster."""
import argparse
from heapq import merge
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np

from review import HERE, PUBLIC, neighbors, order_calls, readings

TARGET = 132


def prefix_curve(edges):
    owner = {}

    def assign(candidate, visited):
        for ref in edges[candidate]:
            if ref in visited:
                continue
            visited.add(ref)
            before = owner.get(ref)
            if before is None or assign(before, visited):
                owner[ref] = candidate
                return True
        return False

    matched = [0]
    for candidate in range(len(edges)):
        assign(candidate, set())
        matched.append(len(owner))
    return matched


def first_reaches(curve, target):
    if target > curve[-1]:
        return None
    return int(np.searchsorted(curve, target))


def optimal_allocation(first, second, target):
    plans = []
    for hits in range(min(first[-1], target) + 1):
        a = first_reaches(first, hits)
        b = first_reaches(second, target - hits)
        if b is not None:
            plans.append((a + b, a, b, hits))
    return min(plans, default=None)


def day_data(r, project, data, day, inputs, cut, guard):
    graph, sources, _ = inputs
    base = sources["stacked"]
    raw = r.engine.original(data, day, "full")
    np.testing.assert_array_equal(raw[:, 1:], base[:, 1:])
    high = order_calls(base)
    high = high[base[high, 0] >= cut]
    ranked = base[high]
    historical, expanded = readings(guard, r, project, data, day, raw[high])
    edges = [graph.neighbors[graph.order[tuple(row[1:])]][0] for row in ranked]
    readiness = {"strict_chip": np.isfinite(historical).all(axis=1),
                 "parent_SAFE": np.isfinite(expanded).all(axis=1)}
    out = {}
    for name, available in readiness.items():
        selected = [list(links) if keep else [] for links, keep in zip(edges, available, strict=True)]
        curve = prefix_curve(selected)
        for stop in (0, len(ranked) // 2, len(ranked)):
            direct = guard["BASE"].capacity(graph, ranked[:stop], available[:stop])
            if direct != curve[stop]:
                raise ValueError("Incremental match disagrees with the independent sparse solver.")
        out[name] = dict(edges=selected, curve=curve, attempts=len(ranked))
    return ranked, out


def signal_rank(calls, edges, day):
    return (((-score, day, r, c), [(day, k) for k in links])
            for (score, r, c), links in zip(calls, edges, strict=True))


def run(project, data, folder):
    def followup(r, cfar, early, late, cut, _support, _fitted, out):
        guard = runpy.run_path(str(PUBLIC / "west_short_vh_guard_iq_prediction/guard_iq.py"))
        views = {day: day_data(r, project, data, day, frame, cut, guard) for day, frame in late().items()}
        days = sorted(views)
        report = {}
        for name in ("strict_chip", "parent_SAFE"):
            recs = [(day, views[day][0], views[day][1][name]) for day in days]
            globally = [e for _, e in merge(*(signal_rank(calls, obj["edges"], day) for day, calls, obj in recs))]
            shared = prefix_curve(globally)
            minimum = optimal_allocation(*(obj["curve"] for _, _, obj in recs), TARGET)
            report[name] = dict(
                all_attempts=sum(row["attempts"] for _, _, row in recs),
                upper_at_all_attempts=shared[-1],
                global_score_prefix_minimum_attempts=first_reaches(shared, TARGET),
                oracle_budget_split_min_attempts=None if minimum is None else {
                    "combined": minimum[0], "by_day": dict(zip(days, minimum[1:3], strict=True))},
                per_day_upper={day: row["curve"][-1] for day, _, row in recs},
            )
        assert report["parent_SAFE"]["all_attempts"] == 695
        assert report["parent_SAFE"]["upper_at_all_attempts"] == 133
        r.engine.save(out / "minimum_attempts.json", dict(
            target=TARGET, formal_confirmation_scored=False, both_development_dates_used=True,
            second_stage_assignment_oracle_only=True, per_candidate_arrays_written=False, methods=report))
    neighbors.run(project, data, folder, calibrate_followup=followup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    file = HERE / "minimum_attempts.json"
    if file.exists() and not args.verify:
        raise FileExistsError("Existing prefix-capacity result")
    with TemporaryDirectory(prefix="rd_review_prefix_", dir=args.data) as directory:
        stage = Path(directory)
        run(args.project, args.data, stage)
        generated = stage / file.name
        if args.verify:
            if generated.read_bytes() != file.read_bytes():
                raise ValueError("Independent prefix-capacity replay differs.")
        else:
            generated.replace(file)


if __name__ == "__main__":
    main()
