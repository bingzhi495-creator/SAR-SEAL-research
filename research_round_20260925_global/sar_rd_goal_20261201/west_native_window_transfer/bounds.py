"""Audit partial rescoring with the candidate positions and reference graph fixed."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


@dataclass(frozen=True)
class CandidateBank:
    """One acquisition. Neighbors give ship IDs and the role if no ship is nearby."""

    scores: np.ndarray
    adjustable: np.ndarray
    neighbors: Sequence[tuple[Sequence[int], str]]
    reference_count: int


def _max_ship_matches(bank, selected):
    row, column = [], []
    indexes = np.flatnonzero(selected)
    for i, j in enumerate(indexes):
        ids, _ = bank.neighbors[j]
        row.extend([i] * len(ids))
        column.extend(ids)
    if not row:
        return 0
    graph = csr_matrix((np.ones(len(row), dtype=np.int8), (row, column)),
                       shape=(len(indexes), bank.reference_count))
    return int(np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0))


def _assess(banks, threshold, budget):
    certain_roles = Counter()
    forced_count = 0
    fixed_matches = possible_matches = 0
    for bank in banks.values():
        forced = ~bank.adjustable & (bank.scores >= threshold)
        forced_count += int(forced.sum())
        for i in np.flatnonzero(forced):
            ships, other = bank.neighbors[i]
            certain_roles["ship_compatible" if len(ships) else other] += 1
        fixed_matches += _max_ship_matches(bank, forced)
        possible_matches += _max_ship_matches(bank, forced | bank.adjustable)
    duplicate = certain_roles["ship_compatible"] - fixed_matches
    explicit = certain_roles["explicit_nonship"]
    unmatched = certain_roles["unmatched"]
    floor = duplicate + explicit + unmatched
    return dict(threshold=float(threshold) if np.isfinite(threshold) else None,
                forced_calls=forced_count, forced_ship_matches_upper=fixed_matches,
                forced_extra_by_role=dict(explicit_nonship=explicit, unmatched=unmatched, duplicate=duplicate),
                forced_extra_lower=floor, remaining_extra_budget_upper=budget-floor,
                optimistic_ship_matches=possible_matches)


def optimistic_bounds(banks, extra_budget, frozen_thresholds):
    """Bound a common inclusive cutoff when only marked rows can change scores.

    Match optimistically within each acquisition. A maximum matching on forced
    calls can extend to a maximum matching on forced and adjustable calls without
    unmatching any already matched forced call. The extra floor and ship ceiling
    can therefore coexist under ideal matching and arbitrary adjustable scores.

    Frozen entries use supplied early cutoffs. The retrospective prefix search is
    a limit using late labels and ideal choices. Neither result is a detector score
    or a candidate admission rule. A negative remaining budget proves infeasibility.
    """
    if not banks or extra_budget < 0:
        raise ValueError("Expected at least one bank and a nonnegative extra budget.")
    for bank in banks.values():
        if (bank.scores.ndim != 1 or bank.adjustable.dtype != bool or
                bank.scores.shape != bank.adjustable.shape or
                len(bank.scores) != len(bank.neighbors) or not np.isfinite(bank.scores).all()):
            raise ValueError("Scores, adjustable masks and reference neighbors must align.")
    frozen = {name: None if threshold is None else _assess(banks, threshold, extra_budget)
              for name, threshold in frozen_thresholds.items()}
    fixed_scores = np.unique(np.concatenate([bank.scores[~bank.adjustable]
                                             for bank in banks.values()]))[::-1]

    @lru_cache(maxsize=None)
    def prefix(length):
        threshold = fixed_scores[length-1] if length else np.inf
        return _assess(banks, threshold, extra_budget)

    def largest_feasible(target_budget):
        lo, hi = 0, len(fixed_scores) + 1
        while hi - lo > 1:
            midpoint = (lo + hi) // 2
            if prefix(midpoint)["forced_extra_lower"] <= target_budget:
                lo = midpoint
            else:
                hi = midpoint
        return lo

    area_length = largest_feasible(extra_budget)
    joint = None
    # For each attainable false-alarm count, the longest prefix has most ship capacity.
    for budget in range(extra_budget + 1):
        candidate = prefix(largest_feasible(budget))
        ships = candidate["optimistic_ship_matches"]
        if ships > 0 and ships >= 9 * candidate["forced_extra_lower"]:
            if joint is None or ships > joint["optimistic_ship_matches"]:
                joint = candidate
    return dict(frozen=frozen,
                retrospective=dict(area_only=prefix(area_length), area_and_precision90=joint,
                                   first_excluded_fixed_score=(float(fixed_scores[area_length])
                                                               if area_length < len(fixed_scores) else None)))
