"""Audit how confirmed nonship deletions change the strongest recorded RD capacity."""

import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from budget import minimum_cost


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PAIR = PUBLIC / "west_pair_evidence_shared_budget"
CHART = PUBLIC / "west_chart_nonship_linkage"
RECURRENCE = PUBLIC / "west_recurring_nonship_removal"
CLOSURE = PUBLIC / "west_budget_score_closure"
DAY_SIZE = {"20200824": 7591, "20200910": 23015}
TARGET, CAP, DIAGNOSTIC_LIMIT = 132, 3, 32
CHARGES = {"known": ("explicit_nonship",),
           "conservative": ("explicit_nonship", "unmatched")}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load(name, path):
    spec = spec_from_file_location(name, path)
    obj = module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def published_removals(source, data, project, chart_scratch):
    historical, repeat = {}, {}
    with source.isolated_research_imports(project, PUBLIC):
        chart = load("audited_chart_source", CHART / "study.py")
        replay = chart.replay
        visits = {length: 0 for length in DAY_SIZE.values()}
        days_by_size = {length: day for day, length in DAY_SIZE.items()}

        def capture(calls, xy, truth, drop, thresholds, mark_scene):
            length = len(calls)
            visits[length] += 1
            if visits[length] == 2:
                # The first replay is unedited, followed by the 50, 120 and 200 m scopes.
                keep = (calls[:, 0] >= thresholds["cal_recall80"]) & drop
                historical[days_by_size[length]] = set(map(tuple, calls[keep, 1:]))
            return replay(calls, xy, truth, drop, thresholds, mark_scene)

        with patch.object(chart, "replay", capture):
            chart_result = chart.run(data, project, chart_scratch)
        if any(n != 4 for n in visits.values()) or chart.serialize(chart_result) != (CHART / "results.json").read_bytes():
            raise ValueError("The source chart replay changed")
        if (chart_scratch / "lock.json").read_bytes() != (CHART / "lock.json").read_bytes():
            raise ValueError("The source chart thresholds changed")
    with source.isolated_research_imports(project, PUBLIC):
        recurrence = runpy.run_path(str(RECURRENCE / "removal.py"))
        frames, _ = recurrence["original_inputs"](data, project)
        rows = recurrence["paired_nonship_rows"](frames)["unique_refs"]
        repeat.update({day: set(map(tuple, frames[day].candidates[rows[day], 1:])) for day in DAY_SIZE})
    if sum(map(len, historical.values())) != 3 or any(len(x) != 27 for x in repeat.values()):
        raise ValueError("The exact published removal counts changed")
    return historical, repeat


def assess(core, table, roles, days, graph, score_axes, gate):
    positive = np.flatnonzero(roles == "ship_neighbor")
    match_graph = graph[positive]
    available = np.isfinite(table[:, score_axes])
    high_low = np.where(table[:, 0] >= gate, "high", "low")
    strata = [tuple(flags) + (day, band) for flags, day, band in zip(available, days, high_low, strict=True)]
    result = {}
    for key, charge in CHARGES.items():
        required = core.forced_sets(table[:, score_axes], roles, strata, positive, charge)
        curve = core.shared_curve(required, match_graph, CAP)["matched_by_shared_budget"]
        entry = dict(shared_capacity_0_to_3=curve)
        if key == "conservative":
            certificate = minimum_cost(required, match_graph, target=TARGET, limit=DIAGNOSTIC_LIMIT)
            certified = certificate["certified_minimum"]
            if certified is not None and (certified <= CAP) != (curve[CAP] >= TARGET):
                raise ValueError("Reduced-budget and minimum-charge proofs disagree")
            entry["minimum_charged_for_132"] = certificate
        result[key] = entry
    return result


def run(project, data, working):
    with patch.object(sys, "path", [str(PAIR), *sys.path]):
        source = load("published_pair_capacity", PAIR / "study.py")
    core = load("published_closure", CLOSURE / "closure.py")
    chart_scratch, pair_scratch = working / "chart", working / "pair"
    chart_scratch.mkdir()
    pair_scratch.mkdir()
    chart, recurrent = published_removals(source, data, project, chart_scratch)
    captured_tables = {}
    augment = source.augment

    def capture_axes(table, roles, days, edges, captured):
        extended, controls = augment(table, roles, days, edges, captured)
        coordinates = np.vstack([record[1][:, 1:] for record in captured.values()])
        if len(coordinates) != len(days) or len(extended) != 30606:
            raise ValueError("Current handover is not the whole historical candidate pool")
        captured_tables.update(table=extended, roles=roles, days=np.asarray(days), graph=edges,
                               coordinates=coordinates, old_columns=table.shape[1])
        return extended, controls

    with patch.object(source, "augment", capture_axes):
        baseline = source.run(project, data, pair_scratch)
    if baseline != read(PAIR / "results.json"):
        raise ValueError("The strongest currently published whole-domain capacity must replay exactly")

    day_array, table, roles = (captured_tables[key] for key in ("days", "table", "roles"))
    graph, positions, old_columns = (captured_tables[key] for key in ("graph", "coordinates", "old_columns"))
    baseline_axes = tuple(range(old_columns - 3)) + (old_columns - 2, old_columns - 1)
    common = baseline_axes + (old_columns, old_columns + 1, old_columns + 2)
    choices = {"paired": common + (old_columns + 3, old_columns + 4),
               "shuffled": common + (old_columns + 5, old_columns + 6)}
    chart_mask = np.array([tuple(xy) in chart[day] for day, xy in zip(day_array, positions, strict=True)])
    recurrent_mask = np.array([tuple(xy) in recurrent[day] for day, xy in zip(day_array, positions, strict=True)])
    if (int(chart_mask.sum()), int(recurrent_mask.sum())) != (3, 54):
        raise ValueError("Removed alarm counts do not match the source studies")
    gate = read(CHART / "lock.json")["original_thresholds"]["cal_recall80"]
    outcomes = {}
    for label, drop in (("original", np.zeros(len(roles), dtype=bool)), ("chart", chart_mask),
                        ("recurrent", recurrent_mask), ("combined", chart_mask | recurrent_mask)):
        if not np.all(roles[drop] == "explicit_nonship") or graph[drop].nnz:
            raise ValueError("Only explicitly confirmed nonship rows without a vessel edge may be removed")
        still = ~drop
        result = {name: assess(core, table[still], roles[still], day_array[still], graph[still], axes, gate)
                  for name, axes in choices.items()}
        outcomes[label] = dict(removed_count=int(drop.sum()), scores=result)
        print(label, {key: rows["conservative"] for key, rows in result.items()}, flush=True)

    earlier = {"paired": "with_both_pair_readouts", "shuffled": "with_both_shuffled_readouts"}
    for method, name in earlier.items():
        expected = baseline["extended"]["families"][name]
        found = outcomes["original"]["scores"][method]
        for scope, key in (("known", "confirmed_nonships_only"), ("conservative", "confirmed_plus_unmatched")):
            if found[scope]["shared_capacity_0_to_3"] != expected[key]["matched_by_shared_budget"]:
                raise ValueError("Exact original shared budget curve changed")
    return dict(target=TARGET, shared_cap=CAP, area_km2=baseline["area_km2"],
                candidate_count=baseline["candidate_count"], reference_count=baseline["reference_count"],
                shared_candidates_in_removals=int(np.count_nonzero(chart_mask & recurrent_mask)),
                outcomes=outcomes, reproduced_previous_readouts=True, formal_confirmation_scored=False,
                protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
                source_aggregate_sha256={d.name: digest(d / "results.json") for d in (PAIR, CHART, RECURRENCE)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    final = HERE / "results.json"
    if not args.verify and final.exists():
        raise FileExistsError("Use --verify to retain the original execution")
    with TemporaryDirectory(prefix="verify_nonship_capacity_", dir=HERE) as scratch:
        result = run(args.project, args.data, Path(scratch))
    payload = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf8")
    if args.verify:
        if payload != final.read_bytes():
            raise ValueError("Independent replay does not match")
        checked = {"byte_exact_results_sha256": digest(final), "formal_confirmation_scored": False}
        (HERE / "verification.json").write_text(json.dumps(checked, sort_keys=True, indent=2) + "\n", encoding="utf8")
    else:
        with final.open("xb") as save:
            save.write(payload)
