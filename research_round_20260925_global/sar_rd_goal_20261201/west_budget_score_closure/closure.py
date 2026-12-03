"""Exact shared-alert budgets for finite coordinate-wise monotone RD rules."""
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse.csgraph import maximum_bipartite_matching


def matching(graph, rows):
    if not len(rows):
        return 0
    assigned = maximum_bipartite_matching(graph[rows], perm_type="column")
    return int(np.count_nonzero(assigned >= 0))


def encode(ids):
    mask = 0
    for value in ids:
        mask |= 1 << int(value)
    return mask


def shared_curve(required, graph, budget):
    """Apply the same negative set to every admissible matched vessel."""
    groups = defaultdict(list)
    for row, needed in enumerate(required):
        if len(needed) <= budget:
            groups[encode(needed)].append(row)

    # An optimal admitted negative set is the union of the sets forced by its
    # matched positives. A negative outside this union cannot increase recall.
    possibilities = {0}
    for forced in sorted(groups):
        if forced:
            possibilities |= {forced | allowed for allowed in possibilities
                              if (forced | allowed).bit_count() <= budget}

    best = [0] * (budget + 1)
    unique_row_sets = {}
    for allowed in possibilities:
        rows = list(groups[0])
        subset = allowed
        while subset:
            rows.extend(groups.get(subset, ()))
            subset = (subset - 1) & allowed
        indices = tuple(sorted(rows))
        cost = allowed.bit_count()
        unique_row_sets[indices] = min(unique_row_sets.get(indices, cost), cost)
    for rows, cost in unique_row_sets.items():
        best[cost] = max(best[cost], matching(graph, list(rows)))

    optimistic = [matching(graph, [i for i, row in enumerate(required) if len(row) <= q])
                  for q in range(budget + 1)]
    best = np.maximum.accumulate(best).tolist()
    assert all(a <= b for a, b in zip(best, optimistic, strict=True))
    use = Counter(n for row in required if 0 < len(row) <= budget for n in row)
    return {
        "matched_by_shared_budget": best,
        "matched_by_per_candidate_budget": optimistic,
        "distinct_union_size_at_most_budget": len(possibilities),
        "distinct_eligible_positive_sets": len(unique_row_sets),
        "feasible_positive_rows_at_max_budget": sum(len(row) <= budget for row in required),
        "distinct_charged_rows_blocking_feasible_positives": len(use),
        "charged_rows_blocking_at_least_two_feasible_positives": sum(v >= 2 for v in use.values()),
    }


def forced_sets(scores, roles, strata, positive, charged):
    """Equal scores are admissible together, including exact ties."""
    needed = [set() for _ in positive]
    for regime in set(strata):
        which = np.fromiter((s == regime for s in strata), dtype=bool, count=len(strata))
        negatives = np.flatnonzero(which & np.isin(roles, charged))
        useful = np.isfinite(scores[which]).all(axis=0)
        assert useful[0]  # Every proposal has the original score.
        assert not np.isfinite(scores[which][:, ~useful]).any()
        negative_score = scores[negatives][:, useful]
        for slot, row in enumerate(positive):
            if which[row]:
                comp = (negative_score >= scores[row, useful]).all(axis=1)
                needed[slot] = set(negatives[comp])
    return needed
