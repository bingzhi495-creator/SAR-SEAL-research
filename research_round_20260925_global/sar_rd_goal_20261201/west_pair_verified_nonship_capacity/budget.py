"""Minimize the shared charged alerts for a cardinality-constrained matching."""

from math import ceil

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def minimum_cost(required, graph, *, target, limit):
    if len(required) != graph.shape[0] or target < 1 or limit < 0:
        raise ValueError("Expected one forced set per candidate and a positive matching target")
    eligible = [i for i, alerts in enumerate(required) if len(alerts) <= limit]
    matching = graph[eligible].tocsr()
    relaxed_matches = int(np.count_nonzero(maximum_bipartite_matching(matching, perm_type="column") >= 0))
    if relaxed_matches < target:
        return dict(certified_minimum=None, lower_bound=limit + 1, verified_matched=None,
                    outcome="geometry_at_individual_limit_infeasible", search_cap=limit,
                    individual_limit_matching=relaxed_matches)

    edge_row, edge_ship = matching.nonzero()
    edge_count = len(edge_row)
    costs = sorted({a for index in eligible for a in required[index]})
    cost_column = {value: j + edge_count for j, value in enumerate(costs)}
    variable_count = edge_count + len(costs)
    indices, columns, values, lower, upper = [], [], [], [], []

    def add(cols, coeff, lo, hi):
        indices.extend([len(lower)] * len(cols))
        columns.extend(cols)
        values.extend(coeff)
        lower.append(lo)
        upper.append(hi)

    edge_ids = np.arange(edge_count)
    for row, original in enumerate(eligible):
        group = edge_ids[edge_row == row].tolist()
        if not group:
            continue
        add(group, [1] * len(group), 0, 1)
        for neg in sorted(required[original]):
            add(group + [cost_column[neg]], [1] * len(group) + [-1], -np.inf, 0)
    for ship in np.unique(edge_ship):
        group = edge_ids[edge_ship == ship].tolist()
        add(group, [1] * len(group), 0, 1)
    add(edge_ids.tolist(), [1] * edge_count, target, target)
    add(list(cost_column.values()), [1] * len(costs), 0, limit)

    matrix = coo_matrix((values, (indices, columns)), shape=(len(lower), variable_count)).tocsc()
    obj = np.r_[np.zeros(edge_count), np.ones(len(costs))]
    result = milp(obj, integrality=np.ones(variable_count, dtype=np.uint8),
                  bounds=Bounds(np.zeros(variable_count), np.ones(variable_count)),
                  constraints=LinearConstraint(matrix, lower, upper),
                  options={"time_limit": 30.0, "mip_rel_gap": 0.0})
    if result.status == 2:
        return dict(certified_minimum=None, lower_bound=limit + 1, verified_matched=None,
                    outcome="shared_limit_infeasible", search_cap=limit,
                    individual_limit_matching=relaxed_matches)
    if result.status not in (0, 1):
        raise RuntimeError(f"Unexpected optimization status {result.status}: {result.message}")
    lower_bound = getattr(result, "mip_dual_bound", None)
    integral_bound = None if lower_bound is None or not np.isfinite(lower_bound) else max(
        0, ceil(lower_bound - 1e-6)
    )
    if result.x is None:
        return dict(certified_minimum=None, lower_bound=integral_bound, verified_matched=None,
                    outcome="limited_without_incumbent", search_cap=limit,
                    individual_limit_matching=relaxed_matches)

    picked = np.flatnonzero(result.x[:edge_count] > 0.5)
    rows, ships = edge_row[picked], edge_ship[picked]
    if len(picked) != target or len(set(rows)) != target or len(set(ships)) != target:
        raise ValueError("Returned solution is not a matching of the requested size")
    union = set().union(*(required[eligible[i]] for i in rows))
    paid = {key for key, col in cost_column.items() if result.x[col] > 0.5}
    if not union <= paid or len(paid) > limit:
        raise ValueError("Returned matching violates the shared charge constraint")
    verified = len(union)
    proven = integral_bound == verified
    if result.status == 0 and (not proven or abs(result.fun - verified) > 1e-6):
        raise ValueError("Optimal certificate and recomputed forced union disagree")
    return dict(certified_minimum=verified if proven else None,
                lower_bound=integral_bound, incumbent_cost=verified, verified_matched=target,
                forced_alerts=len(union), outcome="optimal" if proven else "limited_with_incumbent",
                search_cap=limit, individual_limit_matching=relaxed_matches)
