"""Measure the exact shared false-alert ceiling with the new ordinary pair-ranking evidence."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from control import counterfactual


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
PAIR = PUBLIC / "west_rd_reversible_pair_ranking"
PREVIOUS = PUBLIC / "west_score_conditional_budget_closure"
LATE = ("20200824", "20200910")
CHARGES = ("confirmed_nonships_only", "confirmed_plus_unmatched")


def load_source(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def isolated_research_imports(*roots):
    initial = set(sys.modules)
    search = sys.path[:]
    bundled_packages = tuple(root / "tools_local" for root in roots)
    try:
        yield
    finally:
        sys.path[:] = search
        for name in set(sys.modules) - initial:
            filename = getattr(sys.modules[name], "__file__", None)
            if filename is None:
                continue
            path = Path(filename)
            is_research = any(path.is_relative_to(root) for root in roots)
            is_package = any(path.is_relative_to(root) for root in bundled_packages)
            if is_research and not is_package:
                del sys.modules[name]


def quarter_readout(values, _margin, _supports):
    return 0.25 * values, {"scale": 0.25}


def paired_scores(project, data, work):
    artifact = read(PAIR / "reversible_pairs_lock.json")
    previous_result = read(PAIR / "reversible_pairs_results.json")
    source = load_source("paired_source", PUBLIC / "west_rd_signed_union" / "study.py")
    objective = load_source("paired_loss", PAIR / "objective.py").PairObjective(reversible=True)
    source.configure_cpu()
    original_ranked, original_fit = source.ranked, source.fit
    frames_memory = {}

    def fit_checked(*args, **kwargs):
        models, facts = original_fit(*args, **kwargs)
        facts["pair_accounting"] = objective.receipt()
        for key in ("updates", "sample_slots", "initial_parameters_sha256", "exposure",
                    "last_batch_losses", "pair_accounting"):
            if facts[key] != artifact["training"][key]:
                raise ValueError(f"Changed pair fit: {key}")
        return models, facts

    def capture(r, frames, arm, replica, gates):
        if arm == "baseline" and replica == 0 and tuple(frames) == LATE and not frames_memory:
            if not (work / "lock.json").is_file():
                raise ValueError("Expected an earlier fitted workpoint lock")
            for day, (graph, inherited, deltas, supports) in frames.items():
                raw = r.engine.original(data, day, "full")
                np.testing.assert_array_equal(raw[:, 1:], inherited[:, 1:])
                residual = np.where(supports["union"], deltas["physical_quarter"][0], np.nan)
                frames_memory[day] = (graph, raw, inherited[:, 0].copy(), residual,
                                      supports["short"], supports["old"])
        return original_ranked(r, frames, arm, replica, gates)

    with patch.multiple(source, fit=fit_checked, ranked=capture):
        source.run(project, data, work, loss_fn=objective, objective="reversible_pair_budget",
                   protocol=HERE / "PROTOCOL_ZH.md", fit_arms=("union_physical",),
                   union_readouts={"physical_quarter": quarter_readout})
    got = read(work / "results.json")
    for arm in ("baseline", "physical_quarter"):
        for reference in ("july_high", "late_same132"):
            if got["report"][arm]["ensemble"][reference] != previous_result["report"][arm]["ensemble"][reference]:
                raise ValueError(f"Changed published pair replay: {arm}/{reference}")
    return frames_memory


def augment(table, roles, days, edges, captured):
    blocks, controls = [], {}
    rx, cx, typed, expected_raw, expected_days = [], [], [], [], []
    row_offset = ref_offset = 0
    for day, (graph, raw, inherited, residual, short, old) in captured.items():
        placebo, controls[day] = counterfactual(inherited, residual, short, old)
        blocks.append(np.column_stack((np.where(short, 0.0, np.nan), np.where(old, 0.0, np.nan),
                                       inherited, residual, inherited + residual,
                                       placebo, inherited + placebo)))
        expected_raw.extend(raw[:, 0])
        expected_days.extend([day] * len(raw))
        for i, (_, row, col) in enumerate(raw):
            matched, other = graph.neighbors[graph.order[(row, col)]]
            rx.extend([row_offset + i] * len(matched))
            cx.extend([ref_offset + int(j) for j in matched])
            typed.append("ship_neighbor" if matched else other)
        row_offset += len(raw)
        ref_offset += len(graph.events)
    expected_edges = csr_matrix((np.ones(len(rx), dtype=bool), (rx, cx)), shape=(row_offset, ref_offset))
    np.testing.assert_array_equal(table[:, 0], expected_raw)
    np.testing.assert_array_equal(days, expected_days)
    np.testing.assert_array_equal(roles, typed)
    if edges.shape != expected_edges.shape or (edges != expected_edges).nnz:
        raise ValueError("Original evidence and pair evidence use different association rows")
    return np.column_stack((table, np.vstack(blocks))), controls


def run(project, data, work):
    with isolated_research_imports(project, PUBLIC):
        captured = paired_scores(project, data, work)
    condition = load_source("registered_score_conditions", PREVIOUS / "condition_closure.py")
    ordinary_summary = condition.summarize
    extended = {}

    def summarize_and_extend(engine, table, roles, days, edges, families, gate):
        ordinary = ordinary_summary(engine, table, roles, days, edges, families, gate)
        if gate is None:
            return ordinary
        combined, controls = augment(table, roles, days, edges, captured)
        baseline, _ = families["with_both"]
        short, old, inherited, residual, corrected, wrong_residual, wrong_total = range(
            table.shape[1], combined.shape[1]
        )
        support = baseline + (short, old)
        shared = support + (inherited,)
        scopes = {
            "registered_axes": (baseline, True),
            "new_support_only": (support, True),
            "with_inherited_rank": (shared, True),
            "with_pair_residual": (shared + (residual,), True),
            "with_pair_total": (shared + (corrected,), True),
            "with_both_pair_readouts": (shared + (residual, corrected), True),
            "with_both_shuffled_readouts": (shared + (wrong_residual, wrong_total), True),
        }
        print("Existing scene, physical support and identity graph reproduced; exact quota families start.", flush=True)
        results = engine["evaluate"](combined, roles, days, edges, 3, scopes, high_gate=gate)
        summary = {name: {charge: family[charge] for charge in CHARGES}
                   for name, family in results["families"].items()}
        for charge in CHARGES:
            old = ordinary["matched"]["with_both"][charge]
            if summary["registered_axes"][charge]["matched_by_shared_budget"] != old:
                raise ValueError("Extended solver changed the existing matched curve")
        extended.update(families=summary, overlap_controls=controls,
                        geometry_only=results["geometry_only_max_match"], same_candidate_edges=True)
        return ordinary

    with patch.object(condition, "summarize", summarize_and_extend):
        registered = condition.run(project, data)
    previous = read(PREVIOUS / "results.json")
    for scope in ("all_pool", "original_high_pool"):
        if registered[scope] != previous[scope]:
            raise ValueError("Previously published closure did not reproduce")
    return dict(
        candidate_count=30606, graph_match_only=extended["geometry_only"],
        reference_count=registered["reference_observations"], area_km2=registered["area_km2"],
        shared_budget=3, matched_reference_target=132, extended=extended,
        pair_source_sha256=digest(PAIR / "reversible_pairs_results.json"),
        prior_closure_sha256=digest(PREVIOUS / "results.json"),
        protocol_sha256=digest(HERE / "PROTOCOL_ZH.md"),
        optimistic_late_identity_diagnostic=True, formal_confirmation_scored=False,
        pair_training_and_operating_points_reproduced=True, past_capacity_reproduced=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    record = HERE / "results.json"
    if not args.verify and record.exists():
        raise FileExistsError("Use --verify to preserve the existing result")
    with TemporaryDirectory(prefix="pair_capacity_", dir=HERE) as work:
        result = run(args.project, args.data, Path(work))
    payload = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf8")
    if args.verify:
        if payload != record.read_bytes():
            raise ValueError("Shared capacity failed independent deterministic replay")
        proof = {"byte_exact_results_sha256": digest(record), "formal_confirmation_scored": False}
        (HERE / "verification.json").write_text(json.dumps(proof, sort_keys=True, indent=2) + "\n", encoding="utf8")
    else:
        with record.open("xb") as out:
            out.write(payload)
