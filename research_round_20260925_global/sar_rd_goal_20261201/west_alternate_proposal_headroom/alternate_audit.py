"""Exact headroom from measured alternate proposals under a unique 120 m reference rule."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "west_alarm_match_tolerance"))
from gate_audit import (EDGE, GROUP_M, LATE, NOMINAL_M, SCOPES, Site, allowed, audit, capacity, components,
                        original, save, scene_for, two_dates)


@dataclass
class RescueGroup:
    baseline: int
    alt_all: int
    alt_new: int
    extra: int


INF = 10 ** 8
RADIUS = 120.
POOLS = ("rd_reserve", "focused_locked", "focused_measured", "union_locked", "union_measured")


def choices(g, selective):
    for added in range(g.alt_all + 1):
        yield added, 0, added, 0
    if g.baseline:
        for added in range(g.alt_new + 1):
            yield g.baseline + added, g.extra, added, 0
            if selective and g.extra:
                yield g.baseline + added, 0, added, 1


def optimize(groups, target, budget):
    current = sum(g.baseline for g in groups)
    deficit = max(0, target - current)
    capacity = sum(g.baseline + g.alt_new for g in groups)
    labels = dict(geometry_base=current, geometric_union=capacity, geometry_deficit=deficit)
    if capacity < target:
        return dict(**labels, min_new_if_whole_groups_only=None,
                    min_old_groups_to_split_at_geometric_minimum=None)

    tally = np.full((budget + 1, target + 1), INF, dtype=int)
    tally[0, 0] = 0
    micro = np.full((budget + 1, deficit + 1, target + 1), INF, dtype=int)
    micro[0, 0, 0] = 0
    columns = np.arange(target + 1)
    for g in groups:
        if not g.baseline and not g.alt_all:
            continue
        after_tally = np.full_like(tally, INF)
        after_micro = np.full_like(micro, INF)
        for ships, extras, added, repairs in choices(g, True):
            if extras > budget:
                continue
            to = np.minimum(target, columns + ships)
            for spent in range(budget + 1 - extras):
                if not repairs:
                    np.minimum.at(after_tally[spent + extras], to, tally[spent] + added)
                if added <= deficit:
                    for used in range(deficit + 1 - added):
                        np.minimum.at(after_micro[spent + extras, used + added], to, micro[spent, used] + repairs)
        tally, micro = after_tally, after_micro
    whole = int(tally[:, target].min())
    split = int(micro[:, :, target].min())
    return dict(**labels, min_new_if_whole_groups_only=whole if whole < INF else None,
                min_old_groups_to_split_at_geometric_minimum=split if split < INF else None)


def verify_sea(data, day, tables, scope):
    xy = np.unique(np.vstack([v[:, 1:] for v in tables]), axis=0)
    np.testing.assert_array_equal(xy, xy.astype(int))
    coords = xy.astype(int)
    block = coords // 512 * 512
    tiles = data / "dense_later_replay" / day
    mask_path = data / "multidate_dense_control" / f"{day}_domain.npz"
    valid_files = set(audit.read(tiles / "grid.json")["files"])
    with np.load(audit.ordinary(mask_path), allow_pickle=False) as sub:
        for r, c in np.unique(block, axis=0):
            name = f"{r}_{c}"
            assert f"{name}.npz" in valid_files
            with np.load(audit.ordinary(tiles / f"{name}.npz"), allow_pickle=False) as z:
                offset = z["offset"]
                sr, sc, h, w = z["core"]
                np.testing.assert_array_equal(offset + [sr, sc], [r, c])
                group = coords[(block[:, 0] == r) & (block[:, 1] == c)]
                a, b = (group - [r, c]).T
                assert np.all((a >= 0) & (a < h) & (b >= 0) & (b < w))
                assert z["domain"][a + sr, b + sc].all()
                if scope == "sub":
                    assert sub[name][a, b].all()
    return len(xy)


def query_sites(day, origin, rows, truth):
    xy = audit.inverse_utm(audit.points(rows, origin))
    refs = np.array([loc for _, loc in truth])
    near = cKDTree(refs).query_ball_point(xy, NOMINAL_M)
    out = []
    for p, neighbors in zip(xy, near, strict=True):
        alternatives = tuple((int(j), truth[j][0], float(np.linalg.norm(p - refs[j]))) for j in neighbors)
        label = "ignored" if any(r == "uncertain" for _, r, _ in alternatives) else (
            "explicit_nonship" if any(r == "nonship" for _, r, _ in alternatives) else "unmatched")
        out.append(Site(day, p, alternatives, label))
    return out


def key_areas(groups):
    ownership = {}
    certs, category, positions = [], [], defaultdict(list)
    for i, g in enumerate(groups):
        old = {(s.day, t) for s in g for t in allowed(s, NOMINAL_M, False)}
        now = {(s.day, t) for s in g for t in allowed(s, RADIUS, True)}
        extra = capacity(g, NOMINAL_M, False, False)["extra"]
        for ref in old:
            assert ownership.setdefault(ref, i) == i
        certs.append(now)
        category.append(("nominal_mixed" if extra else "nominal_ship_only") if old else "nominal_no_ship")
        for s in g:
            positions[s.day].append((s.position, i))
    trees = {day: (cKDTree([p for p, _ in rows]), np.array([i for _, i in rows])) for day, rows in positions.items()}
    return ownership, certs, category, trees


def adjacent(site, trees):
    if site.day not in trees:
        return np.inf, -1
    tree, ids = trees[site.day]
    distance, index = tree.query(site.position)
    return (float(distance), int(ids[index])) if distance <= GROUP_M + 1e-6 else (np.inf, -1)


def pool_report(groups, alternatives, target, budget):
    owners, certs, classes, proximity = key_areas(groups)
    original = set().union(*certs)
    assigned = [set() for _ in groups]
    outside_known = {}
    class_names = defaultdict(set)
    role_count = Counter()
    for site in alternatives:
        new = allowed(site, RADIUS, True)
        if new:
            role_count["unique_ship_120m"] += 1
            ref = site.day, new[0]
            g = owners.get(ref)
            if g is not None:
                assigned[g].add(ref)
                if ref not in original:
                    assert np.min(np.linalg.norm(np.array([p.position for p in groups[g]]) - site.position, axis=1)) <= GROUP_M
                    class_names[f"recover_{classes[g]}"].add(ref)
            else:
                closest = adjacent(site, proximity)
                outside_known[ref] = min(outside_known.get(ref, (np.inf, -1)), closest)
        elif len(site.references) > 1:
            role_count["competing_nominal_references"] += 1
        elif not site.references:
            role_count["unmatched_identity_unknown"] += 1
        else:
            role_count[{"ship": "sole_ship_beyond_120m", "nonship": "sole_explicit_nonship",
                        "uncertain": "sole_undetermined"}[site.references[0][1]]] += 1
    assert sum(role_count.values()) == len(alternatives)
    for ref, (_, side) in outside_known.items():
        class_names["new_reference_no_nearby_old_group" if side == -1 else
                    f"new_reference_near_{classes[side]}"].add(ref)
    geometry = {}
    for name, charge in (("charge_unresolved", True), ("waive_unresolved", False)):
        counts = [capacity(g, RADIUS, True, charge) for g in groups]
        settings = [RescueGroup(len(old), len(options), len(options - old), state["extra"])
                    for old, options, state in zip(certs, assigned, counts, strict=True)]
        settings += [RescueGroup(0, 1, 1, 0) for _ in outside_known]
        geometry[name] = optimize(settings, target, budget)
    return dict(total_alternate_sites=len(alternatives), alternate_reference_roles=dict(role_count),
                distinct_certifiable_alternate_targets=len(set().union(outside_known, *assigned)),
                targets_replacing_already_certified=len(set().union(*assigned) & original),
                positional_rescue_by_group={k: len(v) for k, v in class_names.items()},
                references_new_to_nominal_alarms=len(outside_known),
                exact_capacity=geometry)


def pools_for_day(data, project, day, scope, threshold, focus_cut):
    suffix = "" if scope == "full" else "_sub"
    path = data / "paired_dense_teacher" / f"{day}{suffix}_calls.npz"
    with np.load(audit.ordinary(path), allow_pickle=False) as bank:
        rd, focused = bank["ordinary"], bank["focused_teacher"]
    np.testing.assert_array_equal(rd, original(data, day, scope))
    support = verify_sea(data, day, (rd, focused), scope)
    origin = audit.origin(data, day, original(data, day, "full"))
    truth = audit.references(project, data, day, origin)[scope]
    base_sites = query_sites(day, origin, rd, truth)
    base_xyz = np.array([s.position for s in base_sites])
    gate = two_dates(project, base_xyz)
    kept = {tuple(p[1:]) for p in rd[(rd[:, 0] >= threshold) & ~gate]}
    orig = [s for q, s in zip(rd, base_sites, strict=True) if tuple(q[1:]) in kept]
    rd_alts = {tuple(q[1:]): s for q, s, reject in zip(rd, base_sites, gate, strict=True)
               if tuple(q[1:]) not in kept and not reject}
    foc_sites = query_sites(day, origin, focused, truth)
    veto = two_dates(project, np.array([s.position for s in foc_sites]))
    foc_all = {tuple(q[1:]): s for q, s, reject in zip(focused, foc_sites, veto, strict=True)
               if tuple(q[1:]) not in kept and not reject}
    foc_lock = {tuple(q[1:]): foc_all[tuple(q[1:])] for q in focused
                if q[0] >= focus_cut and tuple(q[1:]) in foc_all}
    assert len(rd_alts) + len(orig) == np.count_nonzero(~gate)
    pools = (rd_alts, foc_lock, foc_all, rd_alts | foc_lock, rd_alts | foc_all)
    return orig, {name: list(p.values()) for name, p in zip(POOLS, pools, strict=True)}, dict(
        same_scope_measured_sea_centers_verified=support, original_rd_candidates=len(rd),
        focused_candidates=len(focused), original_alarm_centers=len(orig), catalogue_rd_rejections=int(gate.sum()),
        catalogue_focused_rejections=int(veto.sum()), known_reference_ships=sum(role == "ship" for role, _ in truth))


def run(data, project, output):
    prior = audit.read(EDGE / "results.json")["scopes"]
    focus_cut = audit.read(PUBLIC / "paired_dense_teacher/thresholds.json")["locks"]["focused_teacher"]["cal_recall80"]
    results = {}
    for scope, (area, ships) in SCOPES.items():
        target, budget = (4 * ships + 4) // 5, int(area // 1000)
        original_point = prior[scope]["methods"]["catalogue"]["locked"]["cal_recall80"]
        alts, base, daily = defaultdict(list), [], {}
        for day in LATE:
            orig, pools, meta = pools_for_day(data, project, day, scope, original_point["threshold"], focus_cut)
            base.extend(orig)
            daily[day] = meta
            for name, rows in pools.items():
                alts[name].extend(rows)
        assert sum(d["known_reference_ships"] for d in daily.values()) == ships
        assert len(base) == sum(original_point["breakdown"].values())
        groups = components(base, False)
        raw = sum(capacity(g, NOMINAL_M, False, False)["ships"] for g in groups)
        assert raw == original_point["tp"]
        analysis = {name: pool_report(groups, rows, target, budget) for name, rows in alts.items()}
        results[scope] = dict(area_km2=area, reference_ships=ships, target=target, extra_budget=budget,
                              original_catalogue_july_alarm_count=len(base), frozen_rd_cut=original_point["threshold"],
                              daily=daily, alternate_pools=analysis)
    save(output, dict(focused_july_high_threshold=focus_cut, unique_nominal_radius_m=NOMINAL_M,
                      required_match_radius_m=RADIUS, nearby_group_radius_m=GROUP_M,
                      group_gate_fixed_dates_separate=True, novel_alt_identity_assumed_verified_in_oracle=True,
                      unchanged_sea_support=True, late_development_oracle_only=True,
                      formal_confirmation_scored=False, scopes=results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("project", type=Path)
    cli.add_argument("--output", type=Path, default=HERE / "results.json")
    args = cli.parse_args()
    run(args.data, args.project, args.output)
