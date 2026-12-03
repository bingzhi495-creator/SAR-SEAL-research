"""Exact paired-score threshold sweeps, with continuous common-distance upper bounds."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_alternate_proposal_headroom"))
from alternate_audit import (EDGE, LATE, RADIUS, SCOPES, allowed, audit, original,
                             query_sites, save, two_dates, verify_sea)

DISTANCES = np.array([0., 20., 40., 60., 80., 100., 120., 160., 200., 240., 320., 400.])
INF = 10 ** 9
EPS = 1.e-6


class Prefix:
    def __init__(self, size):
        self.size = size
        self.total = 0
        self.tree = [0] * (size + 1)
        self.start = 1 << (size.bit_length() - 1) if size else 0

    def add(self, rank, value):
        self.total += value
        index = rank + 1
        while index <= self.size:
            self.tree[index] += value
            index += index & -index

    def sum(self, end):
        """Count at ranks strictly below end."""
        amount = 0
        while end:
            amount += self.tree[end]
            end -= end & -end
        return amount

    def kth(self, number):
        """Zero-based rank of the first prefix attaining number."""
        if number > self.total:
            return self.size
        index = 0
        bit = self.start
        while bit:
            next_index = index + bit
            if next_index <= self.size and self.tree[next_index] < number:
                number -= self.tree[next_index]
                index = next_index
            bit //= 2
        return index


def sweep(x, y, ship, nonship, budget, target, *, units):
    """Enumerate any two lower score cuts, treating every score tie atomically.

    Strict: extras = all reported positions minus distinct uniquely matched ships.
    Units: extras = distinct definite nonship refs; waive duplicates/unresolved.
    """
    keep = np.isfinite(y)
    if units:
        keep &= (ship >= 0) | (nonship >= 0)
    x, y, ship, nonship = (col[keep] for col in (x, y, ship, nonship))
    grid, rank = np.unique(-y, return_inverse=True)
    length = len(grid)
    if not length:
        return (0, None)
    pships = Prefix(length)
    pextra = Prefix(length)
    best_ship, best_nonship = {}, {}
    best_recall, best_extra = 0, INF
    order = np.argsort(-x, kind="stable")
    for j, k in enumerate(order):
        level = int(rank[k])
        vessel, other = int(ship[k]), int(nonship[k])
        if not units:
            pextra.add(level, 1)
        if vessel >= 0:
            previous = best_ship.get(vessel, length)
            if level < previous:
                if previous != length:
                    pships.add(previous, -1)
                    if not units:
                        pextra.add(previous, 1)
                best_ship[vessel] = level
                pships.add(level, 1)
                if not units:
                    pextra.add(level, -1)
        elif units and other >= 0:
            previous = best_nonship.get(other, length)
            if level < previous:
                if previous != length:
                    pextra.add(previous, -1)
                best_nonship[other] = level
                pextra.add(level, 1)
        if j + 1 == len(order) or x[k] != x[order[j + 1]]:
            if pships.total >= target:
                best_extra = min(best_extra, pextra.sum(pships.kth(target) + 1))
            if pships.total > best_recall:
                end = pextra.kth(budget + 1)
                best_recall = max(best_recall, pships.sum(end))
    return (best_recall, None if best_extra == INF else best_extra)


@dataclass
class Scene:
    points: np.ndarray
    scores: np.ndarray
    ship: np.ndarray
    nonship: np.ndarray
    nominal_edges: np.ndarray | None = None


def partner_curves(first, second):
    """Maximum opposite score for every radius, plus fixed mutual nearest partner."""
    n, m = len(first.points), len(second.points)
    strong = np.full((len(DISTANCES), n), -np.inf)
    fixed = np.full_like(strong, -np.inf)
    if not n or not m:
        return strong, fixed
    other = cKDTree(second.points)
    matches = other.query_ball_point(first.points, DISTANCES[-1] + EPS, return_sorted=True)
    back = cKDTree(first.points)
    # Get all nearest-distance ties; choose low source row in both directions.
    closest, primary = back.query(second.points)
    ties = back.query_ball_point(second.points, closest + 1.e-9, return_sorted=True)
    for j, close_rows in enumerate(ties):
        primary[j] = close_rows[0]
    for i, refs in enumerate(matches):
        if not len(refs):
            continue
        distance = np.linalg.norm(second.points[refs] - first.points[i], axis=1)
        j = refs[np.flatnonzero(distance <= distance.min() + 1.e-9)[0]]
        if primary[j] == i:
            fixed[distance.min() <= DISTANCES + EPS, i] = second.scores[j]
        order = np.argsort(distance)
        counts = np.searchsorted(distance[order], DISTANCES + EPS, side="right")
        valid = counts > 0
        values = np.maximum.accumulate(second.scores[np.array(refs)[order]])
        strong[valid, i] = values[counts[valid] - 1]
    return strong, fixed


def scene(day, scope, data, project, offset):
    suffix = "" if scope == "full" else "_sub"
    with np.load(audit.ordinary(data / "paired_dense_teacher" / f"{day}{suffix}_calls.npz"),
                 allow_pickle=False) as bank:
        rows = bank["ordinary"], bank["focused_teacher"]
    np.testing.assert_array_equal(rows[0], original(data, day, scope))
    coverage = verify_sea(data, day, rows, scope)
    origin = audit.origin(data, day, original(data, day, "full"))
    truth = audit.references(project, data, day, origin)[scope]
    result = []
    for table in rows:
        sites = query_sites(day, origin, table, truth)
        xy = np.array([site.position for site in sites])
        accepted = ~two_dates(project, xy)
        assert len(truth) < offset or offset == 0
        pos, neg = (np.full(len(sites), -1, dtype=int) for _ in range(2))
        for i, site in enumerate(sites):
            positive = allowed(site, RADIUS, True)
            if positive:
                pos[i] = offset + positive[0]
            elif len(site.references) == 1 and site.references[0][1] == "nonship":
                neg[i] = offset + site.references[0][0]
        nominal_edges = [(i, offset + ref) for i, row in enumerate(np.flatnonzero(accepted))
                         for ref, role, _ in sites[row].references if role == "ship"]
        result.append(Scene(xy[accepted], table[accepted, 0], pos[accepted], neg[accepted],
                            np.array(nominal_edges, dtype=int).reshape(-1, 2)))
    return tuple(result), dict(verified_measured_centers=coverage,
                               reference_ships=sum(role == "ship" for role, _ in truth),
                               surviving_centers_after_fixed_catalogue=[len(s.points) for s in result])


def observed(x, y, ship, nonship, first_cut, second_cut):
    chosen = np.isfinite(y) & (x >= first_cut) & (y >= second_cut)
    matched = np.unique(ship[chosen & (ship >= 0)]).size
    named = np.unique(nonship[chosen & (nonship >= 0)]).size
    return dict(known_ships=matched, extra_positions=int(chosen.sum()) - matched,
                known_definite_nonship_units=named)


def summary(x, y, ship, nonship, budget, target, units):
    recalled, extra = sweep(x, y, ship, nonship, budget, target, units=units)
    return dict(maximum_known_ships_at_budget=recalled, minimum_extras_at_target=extra)


def report_scope(data, project, scope, target, budget, cuts):
    by_day, metadata = [], {}
    for k, day in enumerate(LATE):
        pair, metadata[day] = scene(day, scope, data, project, 10000 * k)
        by_day.append((pair, [partner_curves(pair[i], pair[1 - i]) for i in range(2)]))

    reports = {}
    for anchor, name in enumerate(("RD_center", "focused_center")):
        x, ship, nonship = (np.concatenate([getattr(pair[anchor], v) for pair, _ in by_day])
                            for v in ("scores", "ship", "nonship"))
        rows = dict(known_ships_geometrically_available=np.unique(ship[ship >= 0]).size)
        growth, prior_rows = [], 0
        for pair, _ in by_day:
            growth.append(pair[anchor].nominal_edges + [prior_rows, 0])
            prior_rows += len(pair[anchor].points)
        lo_source, nominal_ship = np.concatenate(growth).T
        nonship_source = np.flatnonzero(nonship >= 0)
        expanded_x = x[np.r_[lo_source, nonship_source]]
        expanded_ship = np.r_[nominal_ship, np.full(len(nonship_source), -1)]
        expanded_nonship = np.r_[np.full(len(nominal_ship), -1), nonship[nonship_source]]
        for mode_index, mode in enumerate(("any_nearby_partner", "fixed_mutual_nearest")):
            y = np.concatenate([curves[anchor][mode_index] for _, curves in by_day], axis=1)
            points, intervals, nominal_intervals = {}, {}, {}
            for i, radius in enumerate(DISTANCES):
                points[str(int(radius))] = dict(
                    exact_extra_positions=summary(x, y[i], ship, nonship, budget, target, False),
                    relaxed_definite_nonship_units=summary(x, y[i], ship, nonship, budget, target, True),
                    old_july_cuts_at_stated_radius=observed(x, y[i], ship, nonship, cuts[anchor], cuts[1 - anchor]),
                    partner_supported_positions=int(np.isfinite(y[i]).sum()))
                if i:
                    optimistic_y = np.where(ship >= 0, y[i], y[i - 1])
                    bracket = f"{int(DISTANCES[i - 1])}-{int(radius)}"
                    intervals[bracket] = summary(
                        x, optimistic_y, ship, nonship, budget, target, True)
                    # Give ambiguous positives every 200 m ship edge. This can
                    # only overstate a one-to-one 200 m maximum matching.
                    expanded_y = np.r_[y[i, lo_source], y[i - 1, nonship_source]]
                    nominal_intervals[bracket] = summary(
                        expanded_x, expanded_y, expanded_ship, expanded_nonship, budget, target, True)
            rows[mode] = dict(fixed_radii=points, any_radius_interval_relaxation=intervals,
                              nominal_any_ship_interval_relaxation=nominal_intervals)
        reports[name] = rows
    return dict(anchor_families=reports, daily=metadata)


def run(data, project, output):
    earlier = audit.read(EDGE / "results.json")["scopes"]
    focus = audit.read(PUBLIC / "paired_dense_teacher/thresholds.json")["locks"]["focused_teacher"]["cal_recall80"]
    result = {}
    for scope, (area, ships) in SCOPES.items():
        catalogue = earlier[scope]["methods"]["catalogue"]["locked"]["cal_recall80"]
        cuts = (catalogue["threshold"], focus)
        target, budget = (4 * ships + 4) // 5, int(area // 1000)
        measurements = report_scope(data, project, scope, target, budget, cuts)
        assert sum(row["reference_ships"] for row in measurements["daily"].values()) == ships
        result[scope] = dict(reference_ships=ships, area_km2=area, recall_target_ships=target, extra_budget=budget,
                             original_july_cuts_rd_and_focused=cuts, **measurements)
    save(output, dict(scopes=result, distance_radius_range_m=[0, int(DISTANCES[-1])],
                      nominal_reference_uniqueness_m=200, strict_match_radius_m=RADIUS,
                      original_fixed_catalogue_recipes=True, frozen_cuts_used_only_for_explicit_comparison=True,
                      retrospective_threshold_family_bounds=True, formal_confirmation_scored=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    run(args.data, args.project, args.output)
