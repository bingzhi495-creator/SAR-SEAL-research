"""Add one pre-existing early-trained ranking axis to the historical capacity test."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
ROBUST = PUBLIC / "west_rd_robust_scale_controls"
RANGE = PUBLIC / "west_range_mode_shared_capacity"
ROLE = PUBLIC / "west_shared_budget_role_frontier"
DAY_ORDER = ("20200824", "20200910")
READOUTS = ("robust_support", "robust_range", "robust_phase")
CHARGED = ("explicit_nonship", "unmatched")


def load(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read(path):
    return json.loads(path.read_bytes())


def on_import(parent, alias, callback):
    original_spec = parent.spec_from_file_location

    def create(name, path):
        spec = original_spec(name, path)
        if name == alias:
            execute = spec.loader.exec_module

            def annotated(child):
                execute(child)
                callback(child)

            spec.loader.exec_module = annotated
        return spec
    return patch.object(parent, "spec_from_file_location", create)


def append_readout(table, use, readout):
    if readout.shape != (len(table),) or not np.isfinite(readout).all():
        raise ValueError("New score must be complete, finite and aligned")
    return np.column_stack((table, readout)), (*use, table.shape[1])


def frozen_scores(project, data, work):
    robust = load("locked_robust_controls", ROBUST / "study.py")
    saved = {}

    def instrument(source):
        predict = source.predictions

        def observed(previous, engine, frames, fits, *, early):
            if early:
                return predict(previous, engine, frames, fits, early=early)
            if tuple(frames) != DAY_ORDER:
                raise ValueError("Historical dates changed in the preserved replay")
            rank = previous.rank
            names = iter(("inherited", *source.HEADS.keys()))

            def capture(current_engine, local_frames, values):
                if tuple(local_frames) != DAY_ORDER or tuple(values) != DAY_ORDER:
                    raise ValueError("Prior score row order changed")
                name = next(names)
                saved[name] = np.concatenate([values[day] for day in DAY_ORDER])
                return rank(current_engine, local_frames, values)

            saved["row_keys"] = np.vstack([frames[day].raw for day in DAY_ORDER])
            with patch.object(previous, "rank", capture):
                answer = predict(previous, engine, frames, fits, early=early)
            if next(names, None) is not None:
                raise ValueError("Incomplete audit of previous score arms")
            return answer

        source.predictions = observed

    with on_import(robust, "published_percentile_fit", instrument):
        robust.run(project, data, work)
    for name in ("scene_percentile_lock.json", "results.json", "existing_arm_check.json"):
        if (work / name).read_bytes() != (ROBUST / name).read_bytes():
            raise ValueError(f"Exact robust-score source reproduction failed in {name}")
    return saved


def forced_rows(core, table, roles, days, graph, axes, gate):
    marked = np.flatnonzero(roles == "ship_neighbor")
    ranked = table[:, axes]
    bands = np.where(table[:, 0] >= gate, "high", "low")
    strata = [tuple(flags) + (d, b) for flags, d, b in zip(np.isfinite(ranked), days, bands, strict=True)]
    forced = core.forced_sets(ranked, roles, strata, marked, CHARGED)
    return forced, graph[marked]


def dominance_change(core, old, new, edges):
    if len(old) != len(new) or any(not revised <= first for first, revised in zip(old, new, strict=True)):
        raise ValueError("A new comparison axis can only remove old forced charges")
    removed = [first - revised for first, revised in zip(old, new, strict=True)]
    return dict(ships_candidate_rows_with_change=sum(bool(r) for r in removed),
                removed_comparison_pairs=sum(len(r) for r in removed), distinct_removed_charge_rows=len(set().union(*removed)),
                additional_individually_feasible=sum(len(b) > 3 >= len(a) for b, a in zip(old, new, strict=True)),
                attainable_under_individual_budget_only=core.matching(edges, [i for i, r in enumerate(new) if len(r) <= 3]))


def charges_at_capacity(solver, forced, matching, roles, days, maximum):
    problem = solver.SharedBudget(forced, matching, roles, days, target=maximum, limit=3)
    minimum_unmatched = problem.solve(prioritize_unknown=True)["record"]
    min_known = None
    for known_cap in range(4):
        option = problem.solve(cap_known=known_cap)["record"]
        if option["outcome"] == "optimal":
            min_known = option["known"]
            break
        if option["outcome"] != "infeasible":
            raise ValueError("Role classification does not have a certified result")
    if minimum_unmatched["outcome"] != "optimal" or min_known is None:
        raise ValueError("Maximum-capacity witnesses differ across independent solvers")
    return dict(min_explicit_nonship=min_known, min_unmatched=minimum_unmatched["unmatched"])


def count_capacity(project, data, work, predictions, supplement=None):
    source = load("prior_shared_rd_capacity", RANGE / "study.py")
    solver = load("prior_shared_role_solver", ROLE / "certificates.py")
    published = read(RANGE / "results.json")
    capture_pair = source.capture_pair
    stored = {}
    extra = {}

    def capture(verified, pair_module, p, d, output):
        pair = capture_pair(verified, pair_module, p, d, output)
        old = pair["table"]
        keys = np.column_stack((old[:, 0], pair["positions"]))
        np.testing.assert_array_equal(keys, predictions["row_keys"])
        np.testing.assert_allclose(old[:, pair["base_width"] + 2], predictions["inherited"], atol=1e-12, rtol=0.)
        stored.update(pair)
        return pair

    def instrument(verified):
        remove = verified.published_removals
        assess = verified.assess
        assessed = 0

        def removal(pair_module, d, p, output):
            chart, repeat = remove(pair_module, d, p, output)
            stored["removal_sets"] = {day: chart[day] | repeat[day] for day in DAY_ORDER}
            return chart, repeat

        def augmented(core, table, roles, days, graph, axes, gate):
            nonlocal assessed
            old = assess(core, table, roles, days, graph, axes, gate)
            ordinal = assessed
            assessed += 1
            if ordinal not in (5, 11):
                return old
            scope = "original" if ordinal == 5 else "combined"
            keep = np.ones(len(stored["table"]), dtype=bool)
            if scope == "combined":
                keep = np.array([tuple(xy) not in stored["removal_sets"][day]
                                 for day, xy in zip(stored["days"], stored["positions"], strict=True)])
                if int((~keep).sum()) != 55:
                    raise ValueError("Incorrect prior explicit nonship exclusion")
            np.testing.assert_array_equal(stored["table"][keep], table[:, :stored["table"].shape[1]])
            np.testing.assert_array_equal(stored["roles"][keep], roles)
            np.testing.assert_array_equal(stored["days"][keep], days)
            experiment = dict(baseline=old)
            extra[scope] = experiment
            previous_forced, _ = forced_rows(core, table, roles, days, graph, axes, gate)
            for name in ("duplicate_inherited", *READOUTS):
                values = table[:, stored["base_width"] + 2] if name == "duplicate_inherited" else predictions[name][keep]
                modified, active = append_readout(table, axes, values)
                stats = assess(core, modified, roles, days, graph, active, gate)
                if name == "duplicate_inherited" and stats != old:
                    raise ValueError("A duplicate axis unexpectedly changed exact capacity")
                maximum = stats["conservative"]["shared_capacity_0_to_3"][3]
                required, matches = forced_rows(core, modified, roles, days, graph, active, gate)
                experiment[name] = dict(outcome=stats, minimum_role_costs_at_three=
                                        charges_at_capacity(solver, required, matches, roles, days, maximum))
                if supplement is not None:
                    supplement.setdefault(scope, {})[name] = dominance_change(core, previous_forced, required, matches)
                exact = stats["conservative"]["minimum_charged_for_132"]
                print(scope, name, maximum, exact["certified_minimum"], flush=True)
            return old

        verified.published_removals = removal
        verified.assess = augmented

    def require_same_threads(threads):
        if torch.get_num_interop_threads() != threads:
            raise ValueError("Recorded CPU replay configuration differs")

    with patch.object(source, "capture_pair", capture), on_import(source, "verified_removals", instrument):
        with patch.object(torch, "set_num_interop_threads", require_same_threads):
            previous = source.run(project, data, work)
    if previous != published or set(extra) != {"combined", "original"}:
        raise ValueError("Unaugmented shared-budget evidence did not reproduce")
    for scope, cases in extra.items():
        if cases["baseline"] != published["outcomes"][scope]["actual_range_mode"]:
            raise ValueError("Unexpected preceding score axis family")
    return extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--dominance", action="store_true")
    args = parser.parse_args()
    if args.dominance and not args.verify:
        parser.error("--dominance is a supplement to the frozen experiment")
    supplement = {} if args.dominance else None
    prior = HERE / "results.json"
    if prior.is_file() != args.verify:
        raise ValueError("Use --verify exactly for a recorded replay")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with TemporaryDirectory(prefix="west_fused_budget_", dir=args.data) as temp:
        robust = Path(temp) / "robust"
        baseline = Path(temp) / "baseline"
        robust.mkdir()
        baseline.mkdir()
        scores = frozen_scores(args.project, args.data, robust)
        report = count_capacity(args.project, args.data, baseline, scores, supplement)
    summary = dict(outcomes=report, formal_confirmation_scored=False, target=132, shared_budget=3,
                   protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest(),
                   verified_source_sha256={part.name: sha256((part / "results.json").read_bytes()).hexdigest()
                                           for part in (ROBUST, RANGE)})
    blob = (json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf8")
    if args.verify:
        if blob != prior.read_bytes():
            raise ValueError("Independent combined-capacity replay differs")
        proof = dict(byte_exact_results_sha256=sha256(blob).hexdigest(), formal_confirmation_scored=False)
        if supplement is not None:
            extra_path = HERE / "dominance.json"
            data = dict(outcomes=supplement, formal_confirmation_scored=False,
                        diagnostic_protocol_sha256=sha256((HERE / "DOMINANCE_ZH.md").read_bytes()).hexdigest())
            extra = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf8")
            if extra_path.exists():
                if extra != extra_path.read_bytes():
                    raise ValueError("Independent dominance supplement differs")
                proof["byte_exact_dominance_sha256"] = sha256(extra).hexdigest()
            else:
                with extra_path.open("xb") as output:
                    output.write(extra)
        (HERE / "verification.json").write_text(json.dumps(proof, sort_keys=True, indent=2) + "\n",
                                               encoding="utf8", newline="\n")
    else:
        with prior.open("xb") as output:
            output.write(blob)


if __name__ == "__main__":
    main()
