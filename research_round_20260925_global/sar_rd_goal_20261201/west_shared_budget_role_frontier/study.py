"""Replay and split the minimum shared alarm budget by existing role and date."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from certificates import SharedBudget


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "west_range_mode_shared_capacity"
CHARGES = ("explicit_nonship", "unmatched")


def frontier(core, table, roles, days, graph, axes, gate, certificates, *, date_ceiling=None):
    scores = table[:, axes]
    positive = np.flatnonzero(roles == "ship_neighbor")
    high_low = np.where(table[:, 0] >= gate, "high", "low")
    strata = [tuple(valid) + (day, band)
              for valid, day, band in zip(np.isfinite(scores), days, high_low, strict=True)]
    required = core.forced_sets(scores, roles, strata, positive, CHARGES)
    if date_ceiling is not None:
        for day in (None, *sorted(set(days))):
            eligible = roles == "unmatched"
            if day is not None:
                eligible &= days == day
            omitted = set(np.flatnonzero(eligible))
            residual = [needed - omitted for needed in required]
            name = "both_dates" if day is None else str(day)
            date_ceiling[name] = core.shared_curve(residual, graph[positive], 3)["matched_by_shared_budget"]
        if date_ceiling["both_dates"] != certificates["known"]["shared_capacity_0_to_3"]:
            raise ValueError("Unlimited unmatched exemption did not reproduce the known-only curve")
    problem = SharedBudget(required, graph[positive], roles, days, target=132, limit=32)
    optimum = problem.solve()
    previous_value = certificates["conservative"]["minimum_charged_for_132"]["certified_minimum"]
    if optimum["record"]["outcome"] != "optimal" or optimum["record"]["total"] != previous_value:
        raise ValueError("The split solver did not reproduce the previous exact optimum")
    results = {}
    for bound in range(8):
        results[str(bound)] = problem.solve(cap_known=bound, prioritize_unknown=True)["record"]
    exemptions = {}
    for day in (None, *sorted(set(days))):
        exemptions["either_day" if day is None else day] = problem.exemption(3, day)
    return dict(minimum=optimum["record"], minimum_unmatched_by_known_cap=results,
                on_optimal_witness_exclusion=problem.indispensable(optimum),
                optimistic_unmatched_exemption=exemptions,
                joint_budget_capacity=certificates["conservative"]["shared_capacity_0_to_3"])


def run(project, data, work, *, ceilings=None):
    spec = spec_from_file_location("previous_range_mode_experiment", PREVIOUS / "study.py")
    prior = module_from_spec(spec)
    spec.loader.exec_module(prior)
    register = prior.spec_from_file_location
    variants_count = 6
    seen, reports, checks = [], {}, {}

    def install(name, path):
        definition = register(name, path)
        if name != "verified_removals":
            return definition
        original_exec = definition.loader.exec_module

        def execute(loader_module):
            original_exec(loader_module)
            assess = loader_module.assess

            def observe(core, table, roles, days, graph, axes, gate):
                existing = assess(core, table, roles, days, graph, axes, gate)
                index = len(seen)
                seen.append(len(table))
                ordinal = index % variants_count
                if ordinal in (0, variants_count - 1):
                    scope = "original" if index < variants_count else "combined"
                    name = "paired" if ordinal == 0 else "actual_range_mode"
                    supplemental = None if ceilings is None else ceilings.setdefault(scope, {}).setdefault(name, {})
                    value = frontier(core, table, roles, days, graph, axes, gate, existing, date_ceiling=supplemental)
                    reports.setdefault(scope, {})[name] = value
                    checks.setdefault(scope, {})[name] = existing
                    print(scope, name, value["minimum"], value["optimistic_unmatched_exemption"],
                          value["on_optimal_witness_exclusion"], flush=True)
                return existing

            loader_module.assess = observe

        definition.loader.exec_module = execute
        return definition

    with patch.object(prior, "spec_from_file_location", install):
        before = prior.run(project, data, work)
    published = json.loads((PREVIOUS / "results.json").read_bytes())
    if before != published or seen != [30606] * 6 + [30551] * 6:
        raise ValueError("Published range-mode validation did not replay exactly")
    for scope, arms in checks.items():
        for name, same in arms.items():
            if same != published["outcomes"][scope][name]:
                raise ValueError("Different axis family observed during the role audit")
    return dict(area_km2=published["area_km2"], candidate_count=published["candidate_count"],
                threshold_scope="historical_development_only", outcomes=reports, target=132,
                combined_exclusion_count=55, area_shared_budget=3, certified_search_limit=32,
                formal_confirmation_scored=False,
                original_certificate_sha256=sha256((PREVIOUS / "results.json").read_bytes()).hexdigest(),
                protocol_sha256=sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--full-date", action="store_true")
    args = parser.parse_args()
    if args.full_date and not args.verify:
        parser.error("--full-date is a supplement checked against the original experiment")
    result_path = HERE / "results.json"
    if result_path.exists() != args.verify:
        raise ValueError("Use --verify exactly when replaying an existing result")
    ceilings = {} if args.full_date else None
    with TemporaryDirectory(prefix="west_role_frontier_", dir=args.data) as scratch:
        report = run(args.project, args.data, Path(scratch), ceilings=ceilings)
    contents = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf8")
    if args.verify:
        if contents != result_path.read_bytes():
            raise ValueError("Independent role frontier differs")
        proof = dict(byte_exact_results_sha256=sha256(contents).hexdigest(), formal_confirmation_scored=False)
        if ceilings is not None:
            doc = dict(outcomes=ceilings, area_shared_budget=3, formal_confirmation_scored=False,
                       supplemental_protocol_sha256=sha256((HERE / "DATE_CEILING_ZH.md").read_bytes()).hexdigest())
            extra = (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf8")
            extra_path = HERE / "unlimited_date_exemption.json"
            if extra_path.exists():
                if extra_path.read_bytes() != extra:
                    raise ValueError("Independent unlimited-date result differs")
                proof["byte_exact_date_supplement_sha256"] = sha256(extra).hexdigest()
            else:
                with extra_path.open("xb") as output:
                    output.write(extra)
        (HERE / "verification.json").write_text(json.dumps(proof, sort_keys=True, indent=2) + "\n",
                                               encoding="utf8", newline="\n")
    else:
        with result_path.open("xb") as output:
            output.write(contents)


if __name__ == "__main__":
    main()
