"""Cross-check the registered anomaly audit using separate geometry and grouping."""

import argparse
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist

from collision import BINS, EARLY, EDGES, HERE, LATER, LOCK, digest, load, read


def independent_association(alarms, refs):
    kinds = [role for role, _ in refs]
    # The main audit uses a spatial tree. Enumerate distances directly here.
    square = cdist(np.stack([p for _, p, _ in alarms]), np.stack([p for _, p in refs]), "sqeuclidean")
    captured = set()
    outputs = []
    for row in square:
        adjacent = np.flatnonzero(row <= 200. ** 2)
        ships = [int(j) for j in adjacent if kinds[j] == "ship"]
        free = set(ships) - captured
        negatives = frozenset(int(j) for j in adjacent if kinds[j] == "nonship")
        if free:
            winner = min(free, key=lambda index: (row[index], index))
            captured.add(winner)
            tag = "tp"
        elif ships:
            tag, winner = "duplicate", None
        elif any(kinds[j] == "uncertain" for j in adjacent):
            tag, winner = "ignored", None
        elif negatives:
            tag = "explicit_nonship"
            winner = min(negatives, key=lambda index: (row[index], index))
        else:
            tag, winner = "unmatched", None
        outputs.append((tag, winner, len(adjacent), negatives))
    return outputs


@lru_cache(maxsize=None)
def minimum_distinct(options):
    # One independent legal-identity witness suffices to cover every alarm.
    if not options:
        return 0
    short = min(options, key=len)
    return 1 + min(minimum_distinct(frozenset(row for row in options if j not in row)) for j in short)


def maximum_distinct(options):
    rows = [i for i, ids in enumerate(options) for j in ids]
    cols = [j for ids in options for j in ids]
    if not cols:
        return 0
    graph = csr_matrix((np.ones(len(rows), np.int8), (rows, cols)),
                        shape=(len(options), max(cols) + 1))
    return int((maximum_bipartite_matching(graph, perm_type="column") >= 0).sum())


def compare_event_set(records, claim):
    role = Counter(t for t, _, _, _ in records)
    affected = [(j, options) for t, j, _, options in records if t == "explicit_nonship"]
    locations, hits = np.unique([j for j, _ in affected], return_counts=True)
    alternatives = [v for _, v in affected]
    forced = set().union(*(v for v in alternatives if len(v) == 1))
    assert len(records) == claim["total_alarms"]
    assert claim["alarm_roles"] == role
    assert claim["distinct_nonship_nearest"] == len(locations)
    assert claim["repeated_nonship_alarms"] == len(affected) - len(locations)
    assert claim["nonship_objects_with_multiple_alarms"] == int((hits > 1).sum())
    assert claim["only_candidate_assignment_objects"] == len(forced)
    assert claim["nonship_alarms_with_multiple_eligible_objects"] == sum(len(a) > 1 for a in alternatives)
    assert claim["distinct_nonship_over_all_legal_assignments_bounds"] == [
        minimum_distinct(frozenset(alternatives)), maximum_distinct(alternatives)]


def compare_margins(scores, records, eligible, claim):
    peaks = {"tp": {}, "explicit_nonship": {}}
    for score, (kind, obj, _, _), include in zip(scores, records, eligible, strict=True):
        if include and kind in peaks:
            peaks[kind][obj] = max(score, peaks[kind].get(obj, -np.inf))
    positives = sorted(peaks["tp"].values())
    negatives = sorted(peaks["explicit_nonship"].values())
    assert (len(positives), len(negatives)) == (claim["ship_peaks"], claim["nonship_peaks"])
    assert claim["available"] == bool(positives and negatives)
    if not claim["available"]:
        return 0
    for selected, others, key, sign in (
        (positives, negatives, "ship_to_closest_nonship", -1),
        (negatives, positives, "nonship_to_closest_ship", +1),
    ):
        counts = {k: Counter() for k in BINS}
        for point in selected:
            closest = min(others, key=lambda other: (abs(point - other), -other))
            delta = sign * (point - closest)
            row = counts[BINS[bisect_left(EDGES, abs(delta))]]
            row["count"] += 1
            if delta:
                row["nonship_higher" if delta > 0 else "nonship_lower"] += 1
        for label, counter in counts.items():
            assert Counter(claim[key][label]) == counter
    outranks = [bisect_left(positives, n) for n in negatives]
    assert claim["nonship_outranks_any_ship"] == sum(v > 0 for v in outranks)
    assert claim["nonship_outranks_at_least_one_tenth_of_ships"] == sum(10*v >= len(positives) for v in outranks)
    assert claim["nonship_outranks_at_least_half_of_ships"] == sum(2*v >= len(positives) for v in outranks)
    assert claim["nonship_outranks_all_ships"] == sum(v == len(positives) for v in outranks)
    return len(positives) + len(negatives)


def verify(data):
    result = read(HERE / "results.json")
    assert result["formal_confirmation"] == "unscored" and digest(LOCK) == result["frozen_thresholds_sha256"]
    locks = read(LOCK)["locks"]["aligned"]
    checked_margins, candidates, checked_points = 0, 0, 0
    pooled = []
    for day in EARLY + LATER:
        score, alarms, refs, qualified, area = load(data, day)
        records = independent_association(alarms, refs)
        candidates += len(records)
        if day in EARLY:
            selection = [number == 1 and obj is not None and qualified[obj] for _, obj, number, _ in records]
            checked_margins += compare_margins(score, records, selection, result["early_training"][day])
            continue
        claim = result["late_development"][day]
        assert claim["reference_roles"] == Counter(k for k, _ in refs)
        assert abs(claim["area_km2"] - area) < 1e-8 and len(score) == claim["candidate_count"]
        pooled_cut = result["same_132_threshold"]
        seen_ships = sorted((s for s, (tag, _, _, _) in zip(score, records) if tag == "tp"), reverse=True)
        needed = (4 * claim["reference_roles"]["ship"] + 4) // 5
        day_cut = seen_ships[needed - 1]
        pooled.extend(seen_ships)
        for term, threshold in ((claim["pooled_first_recall80"], pooled_cut),
                                 (claim["day_first_recall80"], day_cut),
                                 *((claim["locked"][name], t) for name, t in locks.items())):
            assert term["threshold"] == threshold
            for condition, matches in (
                ("strictly_before", score > threshold),
                ("including_whole_group", score >= threshold),
                ("tied_group", score == threshold),
            ):
                compare_event_set([row for row, keep in zip(records, matches, strict=True) if keep],
                                  term[condition])
                checked_points += 1
        checked_margins += compare_margins(score, records, np.ones(len(score), bool), claim["margins_all_peaks"])
        checked_margins += compare_margins(score, records, score >= pooled_cut, claim["margins_at_same_132"])
    assert sorted(pooled, reverse=True)[131] == result["same_132_threshold"]
    return dict(original_candidates_compared=candidates, published_event_groups_checked=checked_points,
                exact_nearest_score_conflicts_recomputed=checked_margins,
                association="independent full distance matrix", alternative_assignment="independent hitting set and maximum bipartite matching",
                frozen_thresholds_identical=True, formal_confirmation="unscored")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    result = verify(parser.parse_args().data)
    (HERE / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
