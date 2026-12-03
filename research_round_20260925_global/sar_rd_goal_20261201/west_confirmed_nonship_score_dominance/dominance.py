"""Measure confirmed-nonship obstruction across ordinary physical RD scores."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from math import ceil, floor
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_joshi_rd_cfar_baseline"))
import cfar

NAMES = ("original", *cfar.ARMS)
FAMILIES = {
    "raw": ("original",),
    "os": ("os",),
    "joshi_k": ("joshi_k",),
    "joshi_vh": ("joshi_k_vh",),
    "os_and_k": ("os", "joshi_k"),
    "raw_os_k": ("original", "os", "joshi_k"),
    "all_physical_and_raw": NAMES,
}
RECTANGLES = (("os", "joshi_k"), ("original", "joshi_k"), ("os", "joshi_k_vh"))


def summarize_coverage(frames):
    totals = {}
    for day, (graph, high, values) in frames.items():
        present = np.isfinite(values).all(axis=1)
        all_roles = Counter(row[1] for row in graph.mark(high))
        supported = Counter(row[1] for row in graph.mark(high[present]))
        missing = Counter(row[1] for row in graph.mark(high[~present]))
        totals[day] = {"all_original_high": dict(all_roles), "supported_only": dict(supported),
                       "unsupported_only": dict(missing), "shared_rows": int(present.sum())}
    return totals


def pool(frames):
    score, group, roles = [], [], []
    edge_r, edge_c = [], []
    rows, refs = 0, 0
    for day, (graph, high, values) in frames.items():
        keep = np.isfinite(values).all(axis=1)
        p = high[keep]
        score.append(np.column_stack((p[:, 0], values[keep])))
        group.extend([day] * len(p))
        for i, (_, row, col) in enumerate(p):
            ships, other = graph.neighbors[graph.order[(row, col)]]
            edge_r.extend([rows + i] * len(ships))
            edge_c.extend([refs + int(ref) for ref in ships])
            roles.append("known_ship_neighbor" if len(ships) else other)
        rows += len(p)
        refs += len(graph.events)
    edges = csr_matrix((np.ones(len(edge_r), dtype=bool), (edge_r, edge_c)), shape=(rows, refs))
    return np.vstack(score), np.array(roles), np.array(group), edges


def matched(edges, mask):
    restricted = edges[mask]
    if restricted.nnz == 0:
        return 0
    return int(np.sum(maximum_bipartite_matching(restricted, perm_type="column") >= 0))


def dominators(scores, nonship):
    return np.all(scores[nonship][None, :, :] >= scores[:, None, :], axis=2).sum(axis=1)


def min_count_for_hit(cover, target, upper):
    left, right = 0, upper
    if cover(right) < target:
        return None
    while left < right:
        q = (left + right) // 2
        if cover(q) >= target:
            right = q
        else:
            left = q + 1
    return {"necessary_explicit_budget": int(left),
            "max_matches_at_one_less": cover(left - 1) if left else None,
            "matches_upper_at_budget": cover(left)}


def monotone_bound(scores, roles, groups, edges, budget, target):
    nonship = roles == "explicit_nonship"
    distances = dominators(scores, nonship)
    by_day = [(groups == d) for d in np.unique(groups)]
    local = np.zeros(len(roles), dtype=int)
    for mask in by_day:
        local[mask] = dominators(scores[mask], nonship[mask])
    kept = distances <= budget
    day_split = []
    for allocation in product(range(budget + 1), repeat=len(by_day)):
        if sum(allocation) == budget:
            selected = np.logical_or.reduce([which & (local <= b) for b, which in zip(allocation, by_day, strict=True)])
            day_split.append((matched(edges, selected), allocation))
    tp, allocation = max(day_split, key=lambda a: a[0])
    return dict(strict_budget=int(budget),
                global_monotone_ship_match_upper=matched(edges, kept),
                single_candidate_ship_neighbors_blocked=int(np.sum((roles == "known_ship_neighbor") & ~kept)),
                best_split_by_date_ship_match_upper=tp, retrospective_split_budget=allocation,
                near_80pct_necessary_budget=min_count_for_hit(lambda b: matched(edges, distances <= b),
                                                              target, int(nonship.sum())))


def rectangular(scores, roles, groups, edges, budget, cost):
    """Exhaustive search by first cut; most permissive valid second cut is optimal."""
    x, y = scores.T
    best = None
    for first in np.r_[np.inf, np.unique(x)]:
        admitted = x >= first
        ix = np.flatnonzero(admitted)
        ix = ix[np.argsort(-y[ix], kind="stable")]
        ordered = y[ix]
        end = np.flatnonzero(np.r_[ordered[:-1] != ordered[1:], True]) if len(ix) else np.empty(0, int)
        negative = np.cumsum(cost[ix])[end]
        feasible = end[negative <= budget]
        selected = ix[:feasible[-1] + 1] if len(feasible) else ix[:0]
        mask = np.zeros(len(roles), dtype=bool)
        mask[selected] = True
        hits = matched(edges, mask)
        counted = int(cost[mask].sum())
        criteria = hits, -counted, -len(selected)
        if best is None or criteria > best[0]:
            best = criteria, {"max_known_ship_matches": hits, "charged_count": counted,
                "cut": [float(first) if np.isfinite(first) else None,
                        float(y[selected[-1]]) if len(selected) else None],
                "other_role_counts": dict(Counter(roles[mask])),
                "matches_by_day": {d: matched(edges, mask & (groups == d)) for d in np.unique(groups)}}
    return best[1]


def analyze(r, frames, area, ships, official_gate):
    scores, roles, day, edges = pool(frames)
    budget = floor(area / 1000)
    visible = matched(edges, np.ones(len(roles), dtype=bool))
    target = ceil(.8 * visible)
    bounds = {}
    for label, names in FAMILIES.items():
        cols = [NAMES.index(i) for i in names]
        bounds[label] = monotone_bound(scores[:, cols], roles, day, edges, budget, target)
    rectangles = {}
    confirmed = roles == "explicit_nonship"
    mixed = confirmed | (roles == "unmatched")
    for names in RECTANGLES:
        x = scores[:, [NAMES.index(name) for name in names]]
        rectangles["__".join(names)] = {
            "confirmed_only": rectangular(x, roles, day, edges, budget, confirmed),
            "confirmed_plus_unmatched": rectangular(x, roles, day, edges, budget, mixed)}
    coverage = summarize_coverage(frames)
    min_confirmed = sum(v["unsupported_only"].get("explicit_nonship", 0) for v in coverage.values())
    min_unknown = sum(v["unsupported_only"].get("unmatched", 0) for v in coverage.values())
    raw = cfar.full_reference(r, frames)
    actual = cfar.rank(r, frames, "joshi_k", official_gate) if official_gate is not None else raw
    scorer = r.engine.earlier_score
    return dict(area_km2=area, area_budget=budget, matchable_on_shared=visible, target_80pct_on_shared=target,
                measured_roles=dict(Counter(roles)), coverage=coverage,
                fixed_unsupported_area_floor_confirmed=int(min_confirmed),
                fixed_unsupported_area_floor_plus_unmatched=int(min_confirmed + min_unknown),
                whole_original=scorer.snapshot(raw, r.CUT, ships, area),
                whole_official_joshi=scorer.snapshot(actual, r.CUT, ships, area),
                monotone_upper_bounds=bounds, exhaustive_rectangular_results=rectangles)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(data, project, out):
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    old_lock_file = PUBLIC / "west_joshi_rd_cfar_baseline/lock.json"
    old_results_file = PUBLIC / "west_joshi_rd_cfar_baseline/results.json"
    old = r.engine.audit.read(old_lock_file)
    gate = old["full_scope_filters"]["joshi_k"]["selected"]["score_gate"]
    known = r.engine.audit.read(old_results_file)["scopes"]
    late = {d: cfar.prepare(r, data, d, tuple(r.engine.SCOPES)) for d in r.wind["LATE"]}
    output = {}
    for scope, (area, ships) in r.engine.SCOPES.items():
        frames = {d: cfar.attach(r, data, project, d, scope, shot[0][scope], False) for d, shot in late.items()}
        result = analyze(r, frames, area, ships, gate)
        assert result["whole_original"] == known[scope]["full_original_high"]
        assert result["whole_official_joshi"] == known[scope]["full_rank_filter"]["joshi_k"]
        output[scope] = result
        print(scope, result["fixed_unsupported_area_floor_confirmed"],
              result["matchable_on_shared"], result["monotone_upper_bounds"], flush=True)
    r.engine.save(out / "results.json", {
        "protocol_sha256": digest(HERE / "PROTOCOL_ZH.md"),
        "upstream_existing_july_lock_sha256": digest(old_lock_file),
        "upstream_existing_joshi_results_sha256": digest(old_results_file),
        "previous_original_and_joshi_exactly_replayed": True,
        "operational_joshi_gate": gate, "retrospective_bounds_without_model_training": True,
        "formal_confirmation_read": False, "saved_observation_or_coordinates": False,
        "scopes": output,
    })
    return r


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    sys.path[:0] = [str(args.project / p) for p in ("tools_local", "power_rd_projection", "")]
    if args.verify:
        with TemporaryDirectory(prefix="west_dominance_replay_") as work:
            folder = Path(work)
            r = run(args.data, args.project, folder)
            assert (HERE / "results.json").read_bytes() == (folder / "results.json").read_bytes()
            r.engine.save(HERE / "verification.json", {"byte_exact": True, "sha256": digest(folder / "results.json")})
    else:
        assert not (HERE / "results.json").exists()
        run(args.data, args.project, HERE)


if __name__ == "__main__":
    main()
