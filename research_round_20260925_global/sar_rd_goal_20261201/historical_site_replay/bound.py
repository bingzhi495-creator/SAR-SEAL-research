"""Bound any local-history intervention while leaving the rest of the public search unchanged."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from study import HERE, LATER, calls, catalogue, put, reference_sets, scan


def observations(history, coords, scores, refs, radius):
    # A real eligible match in a history disc has chord distance <= radius + 200
    # from a recorded centre by the triangle inequality. Grant ALL such vessels.
    site_tree = history[0]
    outside = site_tree.query(coords)[0] > radius
    coords, scores = coords[outside], scores[outside]
    roles = np.array([k for k, _ in refs])
    points = np.asarray([pt for _, pt in refs])
    vessels = points[roles == "ship"]
    near = site_tree.query(vessels)[0] <= radius + 200
    tree = cKDTree(coords)
    best = np.full(len(vessels), -np.inf)
    for i, neighbors in enumerate(tree.query_ball_point(vessels, 200)):
        if neighbors:
            best[i] = scores[neighbors].max()
    best[near] = np.inf
    # No valid reference or only explicit nonship -> charged, independent of matching order.
    forced = cKDTree(points[roles != "nonship"]).query(coords)[0] > 200
    explicit = cKDTree(points[roles == "nonship"]).query(coords)[0] <= 200
    return best, scores[forced], scores[forced & explicit], scores[forced & ~explicit]


def curve(rows):
    best, forced, named, unmatched = rows
    thresholds = np.unique(np.r_[np.inf, best[np.isfinite(best)], forced])[::-1]
    def above(a):
        return len(a) - np.searchsorted(np.sort(a), thresholds, side="left")
    u, f, m, z = [above(v) for v in rows]
    assert np.all(f == m + z)
    return thresholds, u, f, m, z


def at_goal(rows, budget):
    t, u, f, m, z = curve(rows)
    n = len(rows[0])
    target = (4 * n + 4) // 5
    valid = np.flatnonzero(u >= target)
    reach = np.flatnonzero(f <= budget)
    i = valid[0] if len(valid) else None
    if i is not None:
        assert int(np.sum(rows[0] >= t[i])) == u[i] and int(np.sum(rows[1] >= t[i])) == f[i]
    safe = np.flatnonzero(m <= budget)
    return dict(ships=n, target=target, budget=budget, grants_from_history_alone=int(np.isposinf(rows[0]).sum()),
        min_extra_at_target=int(f[i]) if i is not None else None,
        explicit_at_that_cut=int(m[i]) if i is not None else None,
        unmatched_at_that_cut=int(z[i]) if i is not None else None,
        ship_upper_bound_at_budget=int(u[reach[-1]]),ship_upper_bound_if_only_explicit_counted=int(u[safe[-1]]))


def cost_by_hits(rows):
    _, u, f, m, _ = curve(rows)
    n = len(rows[0])
    cost = np.full((2, n + 1), np.inf)
    for k in range(n + 1):
        indices = np.flatnonzero(u >= k)
        if len(indices):
            i = indices[0]
            cost[:, k] = f[i], m[i]
    return cost


def freely_chosen_daily_thresholds(rows, n, budget):
    first, second = [cost_by_hits(a) for a in rows]
    all_costs = first[:, :, None] + second[:, None, :]
    hits = np.arange(first.shape[1])[:, None] + np.arange(second.shape[1])[None, :]
    out = {}
    for j, key in enumerate(("all_benchmark_extras", "explicit_nonship_only")):
        best = all_costs[j][5 * hits >= 4 * n].min()
        out[key] = dict(min_at_recall80=int(best) if np.isfinite(best) else None,
                        ship_upper_bound_at_budget=int(hits[all_costs[j] <= budget].max()))
    return out


def main(data):
    scan.geolibs()
    history, _ = catalogue()
    pool = {}
    for day in LATER:
        scopes, aff, inv = reference_sets(day, data)
        for scope in ("full_supported", "external_supported"):
            refs, area = scopes[scope]
            raw, coords = calls(data, day, "external" if scope.startswith("external") else "full", aff, inv)
            for rad in (100, 200, 400, 1000):
                obs = observations(history, coords, raw[:, 0], refs, rad)
                pool.setdefault((scope, rad), []).append((day, obs, area))
    result = {}
    for (scope, rad), samples in pool.items():
        arrays = [a for _, a, _ in samples]
        all_rows = [np.concatenate(v) for v in zip(*arrays)]
        area = sum(item[2] for item in samples)
        budget = int(area // 1000)
        result.setdefault(scope, {})[rad] = dict(area_km2=area, common_threshold=at_goal(all_rows, budget),
            flexible_threshold_by_date=freely_chosen_daily_thresholds(arrays, len(all_rows[0]), budget),
            by_day={d: at_goal(a, int(km // 1000)) for d, a, km in samples})
    put(HERE / "bounds.json", dict(reference_matching_m=200, formal_confirmation_scored=False, results=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    main(p.parse_args().data)
