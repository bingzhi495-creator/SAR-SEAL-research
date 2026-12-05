"""Quantify what July append-only rescue could recover under perfect identity selection."""

import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "west_july_shortlist_local_rd"
spec = spec_from_file_location("july_candidate_proposal_list", SOURCE / "study.py")
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
prior = previous.prior


def match_capacity(candidates, target_ids):
    targets = {ref: i for i, ref in enumerate(sorted(target_ids))}
    row, col = [], []
    for i, links in enumerate(candidates):
        for ref in links:
            if ref in targets:
                row.append(i)
                col.append(targets[ref])
    if not row:
        return 0
    graph = csr_matrix((np.ones(len(row), dtype=np.int8), (row, col)),
                       shape=(len(candidates), len(targets)))
    return int(np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0))


def pool_links(graph, calls):
    return [graph.neighbors[slot][0] for slot in prior.neighbor_slots(graph, calls)]


def novel(candidates, existing):
    taken = set(map(tuple, existing[:, 1:]))
    return candidates[[tuple(x) not in taken for x in candidates[:, 1:]]]


def candidates_and_support(r, project, data, day, registration):
    raw, near_archive, measured, _, readout = previous.prepare(r, project, data, day, registration)
    if readout != prior.read(SOURCE / "lock.json")["by_day"][day]:
        raise ValueError("Previous July candidate pool or measured windows changed")
    original = registration["original_cutoffs"]
    high = raw[raw[:, 0] >= original["raw_high"]]
    strict = raw[raw[:, 0] >= original["raw_strict"]]
    low = raw[raw[:, 0] < original["raw_high"]]
    distance = cKDTree(high[:, 1:]).query(low[:, 1:])[0]
    _, all_lanes, tested, _, _ = prior.prepare(r, project, data, day, original["raw_high"])
    outer = all_lanes["outer"]
    outer_measured = tested["outer"]
    arms = {
        "old_all": raw,
        "old_low_outside_high_200m": low[distance > 10],
        "old_low_inside_high_200m": low[distance <= 10],
        "old_low_outside_short_measured": measured["original_low"],
        "real_near_archive": near_archive["real_single_union"],
        "real_near_measured": measured["real_single_union"],
        "displaced_near_measured": measured["displaced_union"],
        "real_outer_archive": outer["real_single_union"],
        "real_outer_measured_first32": outer_measured["real_single_union"],
        "old_plus_measured_real": prior.unique(np.vstack((
            raw, measured["real_single_union"], outer_measured["real_single_union"]))),
        "measured_real_near_and_outer": prior.unique(np.vstack((
            measured["real_single_union"], outer_measured["real_single_union"]))),
        "old_plus_all_real": prior.unique(np.vstack((
            raw, near_archive["real_single_union"], outer["real_single_union"]))),
    }
    table = prior.unique(np.vstack((raw, *arms.values())))
    print(day, "candidate sets fixed", {name: len(v) for name, v in arms.items()}, flush=True)
    return {"high": high, "strict": strict}, arms, table


def assess(r, project, data, day, pack):
    starts, arms, table = pack
    refs, grid = r.engine.references(project, data, day)
    graph, _ = r.engine.scene(table, r.engine.sphere(table, grid), refs)
    found = graph.ship_ids
    results = {}
    for name, baseline in starts.items():
        reference_marks = graph.mark(baseline)
        counts = Counter(row[1] for row in reference_marks)
        already = {row[2] for row in reference_marks if row[1] == "tp"}
        if len(already) != counts["tp"]:
            raise ValueError("Starting event assignments must be unique")
        known_missed = found - already
        reply = {}
        for arm, candidates in arms.items():
            incoming = novel(candidates, baseline)
            links = pool_links(graph, incoming)
            reachable = {ref for edges in links for ref in edges} & known_missed
            recovered = match_capacity(links, known_missed)
            reassignable = match_capacity(pool_links(graph, prior.unique(np.vstack((baseline, incoming)))), found)
            reply[arm] = dict(incoming=len(incoming), added_reference_neighbors=len(reachable),
                              added_fixed_identity_matches=recovered,
                              total_fixed_identity_upper=len(already) + recovered,
                              reassign_existing_upper=reassignable)
        results[name] = dict(initial_hits=len(already), roles=dict(counts),
                             initially_charged=sum(counts[k] for k in prior.EXTRAS), bounds=reply)
    return dict(reference_ships=len(found), starts=results)


def run(project, data):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    engine = SimpleNamespace(**runpy.run_path(str(prior.PUBLIC / "rd_native_spectral_filter" / "rd_filter.py")))
    registration = prior.read(previous.PARENT / "lock.json")
    inputs = {d: candidates_and_support(engine, project, data, d, registration) for d in prior.DAYS}
    result = {d: assess(engine, project, data, d, pack) for d, pack in inputs.items()}
    combined = {}
    for name in ("high", "strict"):
        starts = [day["starts"][name] for day in result.values()]
        bounds = {arm: {key: sum(s["bounds"][arm][key] for s in starts) for key in fields}
                  for arm, fields in starts[0]["bounds"].items()}
        counts = sum((Counter(start["roles"]) for start in starts), Counter())
        combined[name] = dict(roles=dict(counts), bounds=bounds,
                              initial_hits=counts["tp"], initially_charged=sum(counts[k] for k in prior.EXTRAS))
        print(name, {arm: (v["total_fixed_identity_upper"], v["reassign_existing_upper"])
                     for arm, v in bounds.items()}, flush=True)
    if (sum(d["reference_ships"] for d in result.values()), combined["strict"]["initial_hits"],
        combined["strict"]["initially_charged"], combined["high"]["initial_hits"],
        combined["high"]["initially_charged"]) != (88, 2, 0, 71, 316):
        raise ValueError("Historical baseline evaluation changed")
    return dict(protocol_sha256=prior.sha(HERE / "PROTOCOL_ZH.md"), earlier_lock_sha256=prior.sha(SOURCE / "lock.json"),
                scope_km2=1230.6768, reference_ships=88, historical_optimistic_only=True,
                added_charges_ignored_in_bound=True, formal_confirmation_scored=False,
                by_day=result, totals=combined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    canonical = HERE / "results.json"
    if canonical.exists() != args.verify:
        raise ValueError("Use --verify when original results already exist")
    with TemporaryDirectory(prefix="west_append_reach_", dir=args.data) as folder:
        outcome = Path(folder) / "results.json"
        prior.write(outcome, run(args.project, args.data))
        if args.verify:
            if outcome.read_bytes() != canonical.read_bytes():
                raise ValueError("Independent replay changed result")
            prior.write(HERE / "verification.json", dict(
                byte_exact_sha256=prior.sha(canonical), formal_confirmation_scored=False))
        else:
            outcome.replace(canonical)


if __name__ == "__main__":
    main()
