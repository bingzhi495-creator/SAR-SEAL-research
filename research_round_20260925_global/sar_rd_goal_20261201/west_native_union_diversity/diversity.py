"""Deterministic equal-budget selection from two measured ordinary native proposal lists."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
SOURCE = PUBLIC / "west_native_spectral_proposals"
native = SimpleNamespace(**runpy.run_path(str(SOURCE / "search.py")))
MOST = native.CAP
BLOCK_CELLS = 128
SOURCES = ("real_concentration", "power")
ARMS = ("concentration", "union", "spatial_diversity", "permuted_blocks")
SEED = 23861


def scale_from_july(early):
    scales = {}
    for source in SOURCES:
        for band in native.BANDS:
            scores = early[source, band][:, 0]
            if len(scores) < MOST:
                raise ValueError("Fewer than 12 measured candidates for a required July source")
            q1, median, q3 = np.quantile(scores, [.25, .5, .75])
            scales[f"{source}_{band}"] = [float(median), float(max(q3 - q1, 1e-6))]
    return scales


def build_pool(measured, band, scales):
    sources = {}
    for key in SOURCES:
        original = measured[key, band]
        loc, scale = scales[f"{key}_{band}"]
        rows = original.copy()
        rows[:, 0] = (rows[:, 0] - loc) / scale
        sources[key] = rows
    merged = np.vstack(tuple(sources.values()))
    merged = native.ordered(merged)
    _, first = np.unique(merged[:, 1:], axis=0, return_index=True)
    return sources[SOURCES[0]], merged[np.sort(first)]


def selection(rows, method, day, band, origin, cut=None):
    work = rows if cut is None else rows[rows[:, 0] >= cut]
    if not len(work):
        return work
    if method in ("concentration", "union"):
        return native.nms(work)[:MOST]

    # Absolute nonoverlapping ground blocks within each distance band.
    xy = origin + 20. * np.column_stack((work[:, 2] + .5, -work[:, 1] - .5))
    blocks = np.floor(xy / (20. * BLOCK_CELLS)).astype(int)
    if method == "permuted_blocks":
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(day), native.BANDS.index(band)]))
        blocks = blocks[rng.permutation(len(blocks))]
    chosen = []
    seen = set()

    def clear(position):
        return not any(np.linalg.norm(work[position, 1:] - work[j, 1:]) <= 6. for j in chosen)

    for i, block in enumerate(map(tuple, blocks)):
        if block not in seen and clear(i):
            chosen.append(i)
            seen.add(block)
            if len(chosen) == MOST:
                return work[chosen]
    for i in range(len(work)):
        if i not in chosen and clear(i):
            chosen.append(i)
            if len(chosen) == MOST:
                break
    return work[chosen]


def counts(rows, origin):
    xy = origin + 20. * np.column_stack((rows[:, 2] + .5, -rows[:, 1] - .5))
    cells = np.floor(xy / (BLOCK_CELLS * 20.)).astype(int)
    return dict(queries=len(rows), occupied_nonoverlapping_ground_blocks=len(np.unique(cells, axis=0)))


def choose_pools(measured, scales):
    pools = {}
    for band in native.BANDS:
        concentration, union = build_pool(measured, band, scales)
        pools[band] = {arm: concentration if arm == "concentration" else union for arm in ARMS}
    return pools


def lock_july(early, original_parent_lock):
    rebuilt = {f"{key[0]}_{key[1]}": item for key, item in native.cutoffs(early[2]).items()}
    if rebuilt != original_parent_lock["candidate_admission"] or early[-1] != original_parent_lock["early_support"]:
        raise ValueError("July ordinary source proposal banks did not reproduce")
    scales = scale_from_july(early[2])
    pools = choose_pools(early[2], scales)
    cut, counts_by_band = {}, {}
    for band, arms in pools.items():
        cut[band], counts_by_band[band] = {}, {}
        for arm, rows in arms.items():
            selected = selection(rows, arm, native.DAYS[0], band, early[3])
            if len(selected) != MOST:
                raise ValueError("Unable to provide 12 July queries from a required comparison arm")
            cut[band][arm] = float(selected[:, 0].min())
            counts_by_band[band][arm] = counts(selected, early[3])
    return dict(july_date=native.DAYS[0], block_width_m=BLOCK_CELLS * 20, scales=scales, 
                minimum_score=cut, early_selection_geometry=counts_by_band,
                original_parent_candidate_locks_reproduced=True, late_roles_read_before_lock=False,
                formal_confirmation_scored=False)


def identities(rows, state):
    graph, high, original, not_caught, not_covered = state
    extra = rows.copy()
    extra[:, 0] = high[:, 0].min() - 1. - np.arange(len(extra)) / max(1, len(extra))
    result = graph.mark(np.vstack((high, extra)))
    if result[:len(original)] != original:
        raise ValueError("The unchanged original alarm associations did not reproduce")
    appended = result[len(original):]
    roles = Counter(rec[1] for rec in appended)
    hits = {rec[2] for rec in appended if rec[1] == "tp"}
    return dict(extra_queries=len(rows), added_roles=dict(roles), added_ships=len(hits),
                extra_alarms=sum(roles[k] for k in ("explicit_nonship", "unmatched", "duplicate")),
                hits_missing_in_all_original_ranked=len(hits & not_caught),
                hits_outside_original_geometry=len(hits & not_covered))


def evaluate(r, project, data, day, frame, lock, previous):
    original, _, measured, origin, scope = frame
    if scope != previous["scope"]:
        raise ValueError("An ordinary candidate bank or support count differs from the archived run")
    high = original[original[:, 0] >= r.CUT]
    pools = choose_pools(measured, lock["scales"])
    union = np.vstack([pools[band]["union"] for band in native.BANDS])
    rows = np.vstack((original, union))
    _, ids = np.unique(rows[:, 1:], axis=0, return_index=True)
    truth = r.engine.audit.references(project, data, day, origin)["full"]
    graph = r.engine.scene_for(rows[ids], truth, origin)
    old_hits = {m[2] for m in graph.mark(original) if m[1] == "tp"}
    old_potential = graph.potential(graph.order[tuple(row[1:])] for row in original)
    state = graph, high, graph.mark(high), graph.ship_ids - old_hits, graph.ship_ids - old_potential
    all_results = {}
    for cut in (False, True):
        mode = "july_gate" if cut else "exact_quota"
        all_results[mode] = {}
        for arm in ARMS:
            both, by_layer = [], {}
            for band in native.BANDS:
                threshold = lock["minimum_score"][band][arm] if cut else None
                chosen = selection(pools[band][arm], arm, day, band, origin, threshold)
                description = identities(chosen, state)
                if not cut:
                    if len(chosen) != MOST:
                        raise ValueError("A late matched-query arm fell below the 12-query layer count")
                    if arm == "concentration":
                        expected = previous["equal_measured_query_count"][band]["real_concentration"]
                        if description["added_roles"] != expected["roles"]:
                            raise ValueError("Historic equal-count concentration comparator changed")
                both.append(chosen)
                by_layer[band] = dict(**description, **counts(chosen, origin))
            paired = np.vstack(both)
            all_results[mode][arm] = dict(**identities(paired, state), **counts(paired, origin), by_layer=by_layer)
    return dict(
        role_counts_original=dict(Counter(row[1] for row in state[2])),
        all_measured_union_unique_positions=len(np.unique(union[:, 1:], axis=0)),
        geometry_original=native.BASE.capacity(graph, original, np.ones(len(original), dtype=bool)),
        geometry_with_entire_measured_union=native.BASE.capacity(graph, rows[ids], np.ones(len(ids), dtype=bool)),
        candidates_by_distance={band: len(pool["union"]) for band, pool in pools.items()},
        comparisons=all_results,
    )


def emit(path, value, verify):
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    if verify:
        if payload != path.read_bytes():
            raise ValueError(f"Recalculated aggregate differs for {path.name}")
    else:
        path.write_bytes(payload)
    return sha256(payload).hexdigest()


def run(project, data, verify):
    os.environ["SAR_RD_RESEARCH_ROOT"] = str(project)
    sys.path[:0] = [str(project / name) for name in ("tools_local", "power_rd_projection", "local_rd_input", "")]
    r = SimpleNamespace(**runpy.run_path(str(PUBLIC / "rd_native_spectral_filter/rd_filter.py")))
    early = native.prepare(r, project, data, native.DAYS[0])
    prior_lock = json.loads((SOURCE / "lock.json").read_bytes())
    lock = lock_july(early, prior_lock)
    lock["protocol_sha256"] = sha256((HERE / "PROTOCOL_ZH.md").read_bytes()).hexdigest()
    lock_id = emit(HERE / "lock.json", lock, verify)
    previous = json.loads((SOURCE / "results.json").read_bytes())["by_day"]
    late = {d: evaluate(r, project, data, d, native.prepare(r, project, data, d), lock, previous[d])
            for d in native.DAYS[1:]}
    result_id = emit(HERE / "results.json", dict(by_day=late, lock_sha256=lock_id,
                                                formal_confirmation_scored=False), verify)
    if verify:
        emit(HERE / "verification.json", dict(byte_exact={"lock.json": lock_id, "results.json": result_id},
                                             formal_confirmation_scored=False), False)
    print(lock_id, result_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.project, args.data, args.verify)
