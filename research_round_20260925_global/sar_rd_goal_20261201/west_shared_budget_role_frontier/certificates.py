"""Exact role-constrained shared costs over a fixed vessel matching graph."""
from collections import Counter
from math import ceil

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix


class SharedBudget:
    def __init__(self, required, graph, roles, days, *, target, limit):
        if len(required) != graph.shape[0] or target < 1 or limit < 1:
            raise ValueError("Invalid shared budget problem")
        eligible = [i for i, need in enumerate(required) if len(need) <= limit]
        reduced = graph[eligible].tocsr()
        self.edge_row, self.edge_ship = reduced.nonzero()
        self.edge_count = len(self.edge_row)
        self.required = [required[i] for i in eligible]
        self.charges = sorted(set().union(*self.required))
        self.roles = np.asarray(roles)
        self.days = np.asarray(days)
        self.target = target
        self.limit = limit
        self.width = self.edge_count + len(self.charges)
        self.charge_columns = {value: self.edge_count + j for j, value in enumerate(self.charges)}
        if not np.isin(self.roles[self.charges], ("explicit_nonship", "unmatched")).all():
            raise ValueError("Expected charges with known or unresolved role")
        self.unknown = self.roles[self.charges] == "unmatched"

        rr, cc, values, lows, highs = [], [], [], [], []

        def constraint(columns, coefficients, lo, hi):
            rr.extend([len(lows)] * len(columns))
            cc.extend(columns)
            values.extend(coefficients)
            lows.append(lo)
            highs.append(hi)

        edges = np.arange(self.edge_count)
        for row, needed in enumerate(self.required):
            incident = edges[self.edge_row == row].tolist()
            if not incident:
                continue
            constraint(incident, [1] * len(incident), 0, 1)
            for charge in sorted(needed):
                constraint(incident + [self.charge_columns[charge]], [1] * len(incident) + [-1], -np.inf, 0)
        for ship in np.unique(self.edge_ship):
            incident = edges[self.edge_ship == ship].tolist()
            constraint(incident, [1] * len(incident), 0, 1)
        constraint(edges.tolist(), [1] * self.edge_count, target, target)
        matrix = coo_matrix((values, (rr, cc)), shape=(len(lows), self.width)).tocsc()
        self.base = LinearConstraint(matrix, lows, highs)

    def _budget(self, mask, cap):
        columns = self.edge_count + np.flatnonzero(mask)
        values = np.ones(len(columns))
        row = csr_matrix((values, (np.zeros(len(columns), dtype=int), columns)), shape=(1, self.width))
        return LinearConstraint(row, -np.inf, cap)

    def solve(self, *, cap_total=None, cap_known=None, no_exempt=None, day=None,
              prioritize_unknown=False, excluded=()):
        total = self.limit if cap_total is None else cap_total
        if not 0 <= total <= self.limit:
            raise ValueError("Requested limit exceeds the registered total")
        known_mask = ~self.unknown
        fixed_mask = known_mask if day is None else known_mask | (self.days[self.charges] != day)
        weights = 1 + self.limit * self.unknown * bool(prioritize_unknown)
        constraints = [self.base, self._budget(np.ones(len(self.charges), dtype=bool), total)]
        if cap_known is not None:
            constraints.append(self._budget(known_mask, cap_known))
        if no_exempt is not None:
            constraints.append(self._budget(fixed_mask, no_exempt))
        upper = np.ones(self.width)
        for value in excluded:
            upper[self.charge_columns[value]] = 0.
        if self.edge_count < self.target:
            return {"record": dict(outcome="infeasible", certified=True), "witness": set()}

        result = milp(np.r_[np.zeros(self.edge_count), weights], integrality=np.ones(self.width, dtype=np.uint8),
                      bounds=Bounds(0., upper), constraints=tuple(constraints),
                      options={"time_limit": 30., "mip_rel_gap": 0.})
        if result.status == 2:
            return {"record": dict(outcome="infeasible", certified=True), "witness": set()}
        if result.status not in (0, 1):
            raise RuntimeError(f"Unexpected optimization status: {result.message}")
        bound = getattr(result, "mip_dual_bound", None)
        bound = max(0, ceil(bound - 1e-6)) if bound is not None and np.isfinite(bound) else None
        if result.x is None:
            return {"record": dict(outcome="limited_without_incumbent", certified=False, lower_bound_objective=bound),
                    "witness": set()}
        picked = np.flatnonzero(result.x[:self.edge_count] > .5)
        rows, ships = self.edge_row[picked], self.edge_ship[picked]
        if len(picked) != self.target or len(set(rows)) != self.target or len(set(ships)) != self.target:
            raise ValueError("Invalid returned one-to-one matching")
        witness = set().union(*(self.required[i] for i in rows))
        used = set(self.charges[j] for j in np.flatnonzero(result.x[self.edge_count:] > .5))
        if not witness <= used or witness.intersection(excluded) or len(used) > total:
            raise ValueError("Invalid returned shared charges")
        used_ix = np.array([self.charge_columns[q] - self.edge_count for q in sorted(witness)], dtype=int)
        n_unknown = int(self.unknown[used_ix].sum())
        n_known = len(witness) - n_unknown
        if (cap_known is not None and n_known > cap_known
                or no_exempt is not None and fixed_mask[used_ix].sum() > no_exempt):
            raise ValueError("Invalid returned role-specific charges")
        objective = len(witness) + (self.limit * n_unknown if prioritize_unknown else 0)
        certified = bound == objective
        if result.status == 0 and (not certified or abs(result.fun - objective) > 1e-6):
            raise ValueError("Optimal solver objective disagrees with recomputed charges")
        grouped = Counter((str(self.days[q]), str(self.roles[q])) for q in witness)
        record = dict(outcome="optimal" if certified else "limited_with_incumbent", certified=certified,
                      lower_bound_objective=bound, total=len(witness), known=n_known, unmatched=n_unknown,
                      matched=self.target, witness_by_day_role={f"{day}_{role}": n for (day, role), n in grouped.items()})
        return {"record": record, "witness": witness}

    def exemption(self, budget, eligible_day):
        result = self.solve(no_exempt=budget, day=eligible_day)
        record = result["record"]
        if record["outcome"] == "optimal":
            record["minimum_exempted"] = max(0, record["total"] - budget)
        return record

    def indispensable(self, minimum):
        if minimum["record"]["outcome"] != "optimal":
            raise ValueError("An exact total optimum is required")
        total = minimum["record"]["total"]
        groups = Counter()
        for q in sorted(minimum["witness"]):
            alternative = self.solve(cap_total=total, excluded={q})["record"]
            if alternative["outcome"] == "infeasible":
                conclusion = "required_in_every_optimum"
            elif "total" in alternative:
                conclusion = "avoidable_in_another_optimum"
            else:
                conclusion = "unresolved"
            groups[conclusion, str(self.days[q]), str(self.roles[q])] += 1
        return {f"{outcome}_{day}_{role}": n for (outcome, day, role), n in groups.items()}
