"""Fixed shoreline strata for the recorded actual West native-mode axes."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
MODE = PUBLIC / "west_range_mode_shared_capacity"
ROLES = PUBLIC / "west_shared_budget_role_frontier"
STRATA = PUBLIC / "west_negative_source_strata"
VERIFIED = PUBLIC / "west_pair_verified_nonship_capacity"
COAST = PUBLIC / "coastal_scope_density"
DATES = ("20200824", "20200910")
TARGET, CAP = 132, 3
CHARGE = ("explicit_nonship", "unmatched")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capture(project, data, scratch):
    with patch.object(sys, "path", [str(VERIFIED), *sys.path]):
        verified = load("verified_west", VERIFIED / "study.py")
    with patch.object(sys, "path", [str(verified.PAIR), *sys.path]):
        pair_study = verified.load("paired_west", verified.PAIR / "study.py")
    mode = load("recorded_mode_west", MODE / "study.py")
    core = load("shared_existing_west", verified.CLOSURE / "closure.py")
    chart_work, pair_work, mode_work = [scratch / name for name in ("chart", "pair", "mode")]
    for part in (chart_work, pair_work, mode_work):
        part.mkdir()
    chart, recurrence = verified.published_removals(pair_study, data, project, chart_work)
    print("Historical confirmed nonship inputs reproduced", flush=True)
    with pair_study.isolated_research_imports(project, PUBLIC):
        pair = mode.capture_pair(verified, pair_study, project, data, pair_work)
    print("Historical paired rows reproduced", flush=True)
    raw, readouts, arms, support = mode.capture_mode(verified, pair_study, project, data, mode_work)
    print("Historical native actual readout reproduced", flush=True)
    np.testing.assert_array_equal(raw, np.column_stack((pair["table"][:, 0], pair["positions"])))
    np.testing.assert_array_equal(pair["days"], np.repeat(DATES, [verified.DAY_SIZE[d] for d in DATES]))
    if arms[-1] != "actual_range_mode":
        raise ValueError("Unexpected axis selection for the actual native mode")
    drops = np.array([tuple(xy) in (chart[day] | recurrence[day])
                      for day, xy in zip(pair["days"], pair["positions"], strict=True)])
    if drops.sum() != 55 or not np.all(pair["roles"][drops] == "explicit_nonship") or pair["graph"][drops].nnz:
        raise ValueError("The prior 55 former confirmed nonships changed")
    high = read(verified.CHART / "lock.json")["original_thresholds"]["cal_recall80"]
    n = pair["base_width"]
    old = pair["table"].shape[1]
    pair_axes = tuple(range(n - 3)) + (n - 2, n - 1) + tuple(range(n, n + 5))
    k = len(arms) - 1
    axes = pair_axes + (old, old + 1, old + 2 + 2 * k, old + 3 + 2 * k)
    full = np.column_stack((pair["table"], readouts))
    strata = shore_groups(pair_study, project, pair["days"], pair["positions"])
    return verified, core, pair, full, axes, high, drops, strata, support


def shore_groups(source, project, dates, positions):
    both = {key: np.empty(len(dates), dtype=np.int8) for key in ("natural_earth", "gshhg_full")}
    with source.isolated_research_imports(project, PUBLIC):
        with patch.dict(os.environ, {"SAR_RD_RESEARCH_ROOT": str(project)}):
            shore = load("published_shore_groups", COAST / "shorelines.py")
            for date in DATES:
                q = dates == date
                maps, affine, _, _, margin = shore.load_maps(date)
                if margin <= 10_000:
                    raise ValueError("The published shoreline closure guard changed")
                east, north = affine * (positions[q, 1] + .5, positions[q, 0] + .5)
                for name, land in maps.items():
                    both[name][q], _ = shore.point_classes(land, east, north)
    return {"natural_earth_binary": np.minimum(both["natural_earth"], 1),
            "gshhg_binary": np.minimum(both["gshhg_full"], 1),
            "gshhg_three_classes": both["gshhg_full"]}


def evaluate(verified, core, table, roles, days, graph, axes, gate, coast=None):
    scores = table[:, axes]
    positive = np.flatnonzero(roles == "ship_neighbor")
    band = np.where(table[:, 0] >= gate, "high", "low")
    strata = [tuple(finite) + (d, h) for finite, d, h in zip(np.isfinite(scores), days, band, strict=True)]
    if coast is not None:
        strata = [s + (int(c),) for s, c in zip(strata, coast, strict=True)]
    required = core.forced_sets(scores, roles, strata, positive, CHARGE)
    curve = core.shared_curve(required, graph[positive], CAP)["matched_by_shared_budget"]
    certificate = verified.minimum_cost(required, graph[positive], target=TARGET, limit=32)
    minimum = certificate["certified_minimum"]
    if minimum is not None and (minimum <= CAP) != (curve[CAP] >= TARGET):
        raise ValueError("Exact shared-budget and matching certificate disagree")
    return dict(shared_capacity_0_to_3=curve, minimum_charged_for_132=certificate,
                existing_ship_neighbor_count=len(positive), distinct_score_strata=len(set(strata)))


def run(project, data, scratch):
    verified, core, pair, full, axes, high, drops, coasts, support = capture(project, data, scratch)
    previous = read(MODE / "results.json")
    role_certificate = read(ROLES / "results.json")
    edged = int(np.count_nonzero(pair["graph"].getnnz(axis=0)))
    # The graph has a slot for all events, including unlinked nonship/uncertain records.
    if (previous["candidate_count"] != len(full) or previous["reference_count"] != 165
            or pair["graph"].shape[0] != len(full) or edged > previous["reference_count"]):
        raise ValueError("The original capacity or historical denominator changed")
    outcome = {}
    for label, mask in (("original", np.ones(len(full), dtype=bool)), ("combined", ~drops)):
        args = (verified, core, full[mask], pair["roles"][mask], pair["days"][mask], pair["graph"][mask], axes, high)
        source = previous["outcomes"][label]["actual_range_mode"]["conservative"]
        expected_min = role_certificate["outcomes"][label]["actual_range_mode"]["minimum"]["total"]
        control = evaluate(*args)
        if (control["shared_capacity_0_to_3"] != source["shared_capacity_0_to_3"]
                or control["minimum_charged_for_132"]["certified_minimum"] != expected_min):
            raise ValueError("Original shared budget curve or role minimum did not reproduce")
        print(label, "no_new_shore_split", control["shared_capacity_0_to_3"], expected_min, flush=True)
        calculations = {"no_new_shore_split": control}
        for name, code in coasts.items():
            values = evaluate(*args, coast=code[mask])
            values["coastal_class_counts"] = {str(int(k)): int(v) for k, v in Counter(code[mask]).items()}
            if any(a < b for a, b in zip(values["shared_capacity_0_to_3"], control["shared_capacity_0_to_3"], strict=True)):
                raise ValueError("A deterministic added stratum cannot reduce an optimum")
            print(label, name, values["shared_capacity_0_to_3"], values["minimum_charged_for_132"], flush=True)
            calculations[name] = values
        outcome[label] = calculations
    return dict(historical_upper_only=True, official_confirmation_scored=False, outcomes=outcome,
                nominal_area_km2=previous["area_km2"], candidates=len(full), references=previous["reference_count"],
                graph_event_columns=pair["graph"].shape[1], graph_ship_reference_columns_with_edge=edged,
                target=TARGET, shared_conservative_budget=CAP, confirmed_removed=int(drops.sum()),
                native_support_by_date=support, protocol_sha256=sha(HERE / "PROTOCOL_ZH.md"),
                prior_scope_sha256={x.name: sha(x / "results.json") for x in (MODE, ROLES, STRATA)},
                class_key={"0":"offshore", "1":"nearshore or nonoffshore if binary", "2":"mapped land"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("historical_project", type=Path)
    cli.add_argument("ordinary_completed_data", type=Path)
    args = cli.parse_args()
    if (HERE / "results.json").exists():
        raise SystemExit("Use a different isolated location for a subsequent audit.")
    with TemporaryDirectory(dir=HERE, prefix="bounded_replay_") as work:
        outcome = run(args.historical_project.resolve(), args.ordinary_completed_data.resolve(), Path(work))
    with (HERE / "results.json").open("x", encoding="utf8") as f:
        f.write(json.dumps(outcome, indent=2, sort_keys=True, allow_nan=False) + "\n")
