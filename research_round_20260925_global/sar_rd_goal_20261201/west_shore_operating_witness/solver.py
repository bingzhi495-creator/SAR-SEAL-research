"""Exact monotone acceptance and actual charged duplicates for a fixed event graph."""
from math import ceil

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def solve(positive_requirements, charge_requirements, graph, *, target, limit, inspect=None, ordered_preferences=None):
    """Accept a closed set of ship-neighbor rows and meet target with unique assignments."""
    count = graph.shape[0]
    if len(positive_requirements) != count or len(charge_requirements) != count or target < 1 or limit < 0:
        raise ValueError("Invalid closure input")
    graph = graph.tocsr()
    edge_rows, edge_targets = graph.nonzero()
    edges = count + np.arange(len(edge_rows))
    negative = sorted(set().union(*charge_requirements))
    cost_columns = {value: count+len(edges)+j for j,value in enumerate(negative)}
    width = count + len(edges) + len(negative)
    rr, cc, vv, lower, upper = [], [], [], [], []

    def add(columns, coefficients, low, high):
        rr.extend([len(lower)]*len(columns))
        cc.extend(columns)
        vv.extend(coefficients)
        lower.append(low)
        upper.append(high)

    for i, (other_positive, costs) in enumerate(zip(positive_requirements, charge_requirements, strict=True)):
        exits = edges[edge_rows == i].tolist()
        add(exits+[i], [1]*len(exits)+[-1], -np.inf, 0)
        for other in sorted(other_positive-{i}):
            add([i,other],[1,-1],-np.inf,0)
        for cost in sorted(costs):
            add([i,cost_columns[cost]],[1,-1],-np.inf,0)
    for ref in np.unique(edge_targets):
        incident = edges[edge_targets == ref].tolist()
        add(incident, [1]*len(incident),0,1)
    if ordered_preferences is not None:
        order, preferences = ordered_preferences
        if sorted(order)!=list(range(count)) or len(preferences)!=count:
            raise ValueError("Invalid fixed greedy order and preference rows")
        edge_by_pair = {(int(i),int(j)):int(k) for i,j,k in zip(edge_rows,edge_targets,edges,strict=True)}
        already = {}
        for i in order:
            wanted = preferences[i]
            if set(wanted)!=set(edge_targets[edge_rows==i]) or len(wanted)!=len(set(wanted)):
                raise ValueError("Greedy preference edges differ from the matching graph")
            preferred_columns = []
            for j in wanted:
                col = edge_by_pair[i,j]
                earlier = already.get(j,[])
                add([i]+earlier+preferred_columns+[col],
                    [1]+[-1]*(len(earlier)+len(preferred_columns)+1),-np.inf,0)
                preferred_columns.append(col)
            for j in wanted:
                already.setdefault(j,[]).append(edge_by_pair[i,j])
    add(edges.tolist(),[1]*len(edges),target,np.inf)
    costs = np.ones(width)
    costs[edges] = -1
    add(np.arange(width), costs,0,limit)
    matrix = coo_matrix((vv,(rr,cc)),shape=(len(lower),width)).tocsc()
    constraint = LinearConstraint(matrix,lower,upper)
    result = milp(costs,integrality=np.ones(width,dtype=np.uint8),bounds=Bounds(0.,1.),constraints=constraint,
                  options={"time_limit":45,"mip_rel_gap":0.})
    if result.status == 2:
        return dict(certified_infeasible=True, certified_minimum=None, lower_bound=limit+1)
    if result.status not in (0,1):
        raise ValueError(result.message)
    bound = getattr(result,"mip_dual_bound",None)
    if bound is not None and np.isfinite(bound):
        bound = max(0,ceil(bound-1e-6))
    else:
        bound = None
    if result.x is None:
        return dict(certified_infeasible=False, certified_minimum=None, lower_bound=bound, no_incumbent=True)
    active = set(np.flatnonzero(result.x[:count]>.5).tolist())
    if any(not positive_requirements[i]<=active for i in active):
        raise ValueError("Returned ship-neighbor set is not monotone")
    forced_negative = set().union(*(charge_requirements[i] for i in active))
    paid = {row for row,col in cost_columns.items() if result.x[col]>.5}
    matched = int(np.count_nonzero(maximum_bipartite_matching(graph[sorted(active)],perm_type="column")>=0))
    if ordered_preferences is not None:
        assigned = set()
        for i in order:
            if i in active:
                available = next((j for j in preferences[i] if j not in assigned),None)
                if available is not None:
                    assigned.add(available)
        matched = len(assigned)
    chosen = np.flatnonzero(result.x[edges]>.5)
    if (not forced_negative<=paid or matched<target or len(chosen)<target
            or len(set(edge_rows[chosen]))!=len(chosen) or len(set(edge_targets[chosen]))!=len(chosen)
            or any(i not in active for i in edge_rows[chosen])):
        raise ValueError("Invalid one-to-one incumbent")
    duplicates = len(active)-matched
    verified = len(forced_negative)+duplicates
    if verified>limit or result.status==0 and (bound!=verified or abs(verified-result.fun)>1e-6):
        raise ValueError("Certified utility disagrees with independent computed counts")
    record = dict(certified_infeasible=False, certified_minimum=verified if verified==bound else None,
                  lower_bound=bound, incumbent_cost=verified, matched=matched, duplicates=duplicates,
                  charged_nonship_or_unmatched=len(forced_negative), active_ship_neighbor_count=len(active))
    if inspect is not None:
        record["witness"] = inspect(sorted(active),sorted(forced_negative))
    return record


def positive_closure(scores, memberships, indices):
    values = scores[indices]
    result = [set() for _ in indices]
    groups = {}
    for local, full in enumerate(indices):
        groups.setdefault(memberships[full],[]).append(local)
    for where in groups.values():
        part = values[where]
        finite = np.isfinite(part[0])
        if not np.array_equal(np.isfinite(part),np.broadcast_to(finite,part.shape)):
            raise ValueError("Missing scores differ inside a stratum")
        comparison = (part[:,None,finite]>=part[None,:,finite]).all(2)
        for k, slot in enumerate(where):
            result[slot] = {where[j] for j in np.flatnonzero(comparison[:,k])}
    return result
