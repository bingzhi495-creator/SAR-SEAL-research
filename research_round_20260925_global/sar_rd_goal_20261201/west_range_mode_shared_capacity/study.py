"""Replay ordinary VH readouts on the previously verified shared alert budget."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
VERIFIED = PUBLIC / "west_pair_verified_nonship_capacity"
MODE = PUBLIC / "west_rd_single_vh_range_mode_transfer"
AREA_DAYS = ("20200824", "20200910")


def readout_columns(parent, support, penalties):
    columns = [np.where(support, 0., np.nan), parent]
    for penalty in penalties.values():
        if not np.array_equal(penalty > 0., support) or not np.isfinite(penalty).all():
            raise ValueError("All heads must cover the same native support")
        delta = np.where(support, -.5 * penalty, np.nan)
        columns.extend((delta, parent + delta))
    return np.column_stack(columns)


def capture_pair(verified, source, project, data, output):
    stored = {}
    original = source.augment

    def augment(table, roles, days, graph, captured):
        extended, controls = original(table, roles, days, graph, captured)
        positions = np.vstack([row[1][:, 1:] for row in captured.values()])
        stored.update(table=extended, roles=roles, days=np.asarray(days),
                      graph=graph, positions=positions, base_width=table.shape[1])
        return extended, controls

    with patch.object(source, "augment", augment):
        baseline = source.run(project, data, output)
    if baseline != verified.read(verified.PAIR / "results.json"):
        raise ValueError("The earlier paired capacity did not replay exactly")
    return stored


def capture_mode(verified, source, project, data, output):
    stored, arms = {}, ()
    with source.isolated_research_imports(project, PUBLIC):
        module = verified.load("range_mode_readout", MODE / "study.py")
        arms = module.ARMS
        confirm = module.prior.shared.recalibrate.confirm
        ranked = confirm.ranked

        def capture(r, frames, base_name, arm, width, threshold):
            if tuple(frames) == AREA_DAYS and not stored:
                if not (output / "lock.json").is_file():
                    raise ValueError("Expected July lock before accessing the late frame")
                for day, (_, scores, penalties) in frames.items():
                    baseline = scores["stacked"]
                    raw = r.engine.original(data, day, "full")
                    np.testing.assert_array_equal(raw[:, 1:], baseline[:, 1:])
                    stored[day] = (raw, baseline[:, 0], {name: penalties[name] for name in arms})
            return ranked(r, frames, base_name, arm, width, threshold)

        with patch.object(confirm, "ranked", capture), patch.object(module.prior.shared, "HERE", MODE):
            module.run(project, data, output)
    for name in ("lock.json", "results.json"):
        if (output / name).read_bytes() != (MODE / name).read_bytes():
            raise ValueError(f"Single VH replay differs from the published {name}. "
                             "Start Python with OPENBLAS_NUM_THREADS=1 as in the source study.")
    report = verified.read(MODE / "results.json")["short_waveform_coverage"]
    columns, coverage = [], {}
    for day in AREA_DAYS:
        raw, parent, penalties = stored[day]
        support = penalties[arms[0]] > 0.
        coverage[day] = int(support.sum())
        if coverage[day] != report[f"{day}_full"]["new_support_high"]:
            raise ValueError("Rank readouts disagree with measured support receipt")
        columns.append(readout_columns(parent, support, penalties))
    return np.vstack([stored[day][0] for day in AREA_DAYS]), np.vstack(columns), arms, coverage


def run(project, data, working):
    spec = spec_from_file_location("verified_removals", VERIFIED / "study.py")
    verified = module_from_spec(spec)
    with patch.object(sys, "path", [str(VERIFIED), *sys.path]):
        spec.loader.exec_module(verified)
    with patch.object(sys, "path", [str(verified.PAIR), *sys.path]):
        source = verified.load("prior_paired_capacity", verified.PAIR / "study.py")
    core = verified.load("prior_closure", verified.CLOSURE / "closure.py")
    chart_work, pair_work, mode_work = (working / name for name in ("chart", "pair", "mode"))
    for directory in (chart_work, pair_work, mode_work):
        directory.mkdir()
    chart, recurring = verified.published_removals(source, data, project, chart_work)
    with source.isolated_research_imports(project, PUBLIC):
        pair = capture_pair(verified, source, project, data, pair_work)
    raw, extra, arms, coverage = capture_mode(verified, source, project, data, mode_work)
    np.testing.assert_array_equal(raw, np.column_stack((pair["table"][:, 0], pair["positions"])))
    days = pair["days"]
    np.testing.assert_array_equal(days, np.repeat(AREA_DAYS, [verified.DAY_SIZE[day] for day in AREA_DAYS]))
    dropped = np.array([tuple(xy) in (chart[day] | recurring[day])
                        for day, xy in zip(days, pair["positions"], strict=True)])
    roles, graph = pair["roles"], pair["graph"]
    if dropped.sum() != 55 or not np.all(roles[dropped] == "explicit_nonship") or graph[dropped].nnz:
        raise ValueError("Earlier evidence did not reproduce the same confirmed nonships")
    old_size = pair["base_width"]
    shared = tuple(range(old_size - 3)) + (old_size - 2, old_size - 1)
    pair_axes = shared + tuple(range(old_size, old_size + 5))
    first = pair["table"].shape[1]
    mode_base = pair_axes + (first, first + 1)
    variants = {"paired": pair_axes, "support_and_parent": mode_base}
    for i, name in enumerate(arms):
        variants[name] = mode_base + (first + 2 + 2 * i, first + 3 + 2 * i)
    table = np.column_stack((pair["table"], extra))
    gate = verified.read(verified.CHART / "lock.json")["original_thresholds"]["cal_recall80"]
    outcomes = {}
    past = verified.read(VERIFIED / "results.json")
    for scope, keep in (("original", np.ones(len(table), dtype=bool)), ("combined", ~dropped)):
        scores = {}
        for name, axes in variants.items():
            scores[name] = verified.assess(core, table[keep], roles[keep], days[keep], graph[keep], axes, gate)
            entry = scores[name]["conservative"]
            print(scope, name, entry["shared_capacity_0_to_3"],
                  entry["minimum_charged_for_132"]["certified_minimum"], flush=True)
        if scores["paired"] != past["outcomes"][scope]["scores"]["paired"]:
            raise ValueError("Previously verified original capacity or confirmed-nonship bound changed")
        outcomes[scope] = scores
    return dict(outcomes=outcomes, candidate_count=len(table), confirmed_nonship_removed=int(dropped.sum()),
                reference_count=past["reference_count"], area_km2=past["area_km2"], positive_target=132,
                shared_cap=3, mode_support_by_day=coverage, formal_confirmation_scored=False,
                protocol_sha256=verified.digest(HERE / "PROTOCOL_ZH.md"),
                prior_aggregate_sha256={str(folder.name): verified.digest(folder / "results.json")
                                        for folder in (MODE, VERIFIED, verified.PAIR)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    destination = HERE / "results.json"
    if destination.exists() != args.verify:
        raise ValueError("Use --verify exactly when original results exist")
    with TemporaryDirectory(prefix="west_range_mode_capacity_", dir=args.data) as temp:
        output = run(args.project, args.data, Path(temp))
    payload = (json.dumps(output, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf8")
    if args.verify:
        if destination.read_bytes() != payload:
            raise ValueError("Independent replay differs")
        from hashlib import sha256
        report = dict(byte_exact_results_sha256=sha256(payload).hexdigest(), formal_confirmation_scored=False)
        (HERE / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    else:
        with destination.open("xb") as file:
            file.write(payload)


if __name__ == "__main__":
    main()
