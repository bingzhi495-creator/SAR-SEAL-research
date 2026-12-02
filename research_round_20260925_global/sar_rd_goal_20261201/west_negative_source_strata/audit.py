"""Cross separate historical evidence and shore strata on the ordinary West search."""

import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
for directory in ("historical_site_replay", "coastal_scope_density"):
    sys.path.insert(0, str(HERE.parent / directory))
from study import LATER, POLAR, calls, catalogue, get, mark, reference_sets, veto
from shorelines import REGIONS, load_maps, point_classes

MAPS = ("natural_earth", "gshhg_full")
HISTORY = ("no_records", "mixed_or_other", "one_nonship_day", "multiple_nonship_days")
SCOPES = ("full_supported", "external_supported")
EXTRA_ROLES = ("explicit_nonship", "unmatched", "duplicate")


def history_classes(history, points):
    tree, roles, days, _ = history
    neighborhoods = tree.query_ball_point(points, 200)
    result = np.zeros(len(points), dtype=np.int8)
    for i, idx in enumerate(neighborhoods):
        if not idx:
            continue
        if np.all(roles[idx] == "nonship"):
            result[i] = 3 if len(set(days[idx])) >= 2 else 2
        else:
            result[i] = 1
    prior = veto(history, points)
    np.testing.assert_array_equal(result == 3, prior["two_dates"])
    np.testing.assert_array_equal(result >= 2, prior["one_date"])
    return result


def spatial_references(refs, forward):
    p = np.array([xyz for _, xyz in refs])
    lon = np.degrees(np.arctan2(p[:, 1], p[:, 0]))
    lat = np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))
    return forward.transform(lon, lat)


def make_day(data, day, scene, history, maps, forward, aff, inverse, index, scope):
    refs, area = scene
    bank = "external" if scope.startswith("external") else "full"
    raw, coords = calls(data, day, bank, aff, inverse)
    point_groups = history_classes(history, coords)
    ids = {j: 1 << (index + i) for i, j in enumerate(
        j for j, (role, _) in enumerate(refs) if role == "ship")}
    roles = np.array([role for role, _ in refs])
    alarmloc = aff * (raw[:, 2] + .5, raw[:, 1] + .5)
    refloc = spatial_references(refs, forward)
    region = {m: point_classes(maps[m], *alarmloc)[0] for m in MAPS}
    refregion = {m: point_classes(maps[m], *refloc)[0] for m in MAPS}
    links = cKDTree([pos for _, pos in refs]).query_ball_point(coords, 200)
    near_ships = [sum(ids[j] for j in neighbors if j in ids) for neighbors in links]
    forced = np.array([not any(roles[j] == "uncertain" or j in ids for j in n)
                       for n in links], dtype=bool)
    definite = forced & np.array([bool(n) for n in links], dtype=bool)
    rows = mark(raw, refs, aff, inverse)
    np.testing.assert_array_equal([value for value, _ in rows], raw[:, 0])
    tags = np.array([tag for _, tag in rows])
    np.testing.assert_array_equal(definite, tags == "explicit_nonship")
    np.testing.assert_array_equal(forced, np.isin(tags, ("explicit_nonship", "unmatched")))
    return dict(day=day, area=area, ids=ids, score=raw[:, 0], history=point_groups,
                region=region, refregion=refregion, tags=tags, ships=near_ships,
                forced=forced, definite=definite)


def summarize(cases, threshold, layer):
    days = {}
    for case in cases:
        labels = defaultdict(lambda: defaultdict(Counter))
        n = 0
        k = case["score"] >= threshold
        for r, h, y in zip(case["region"][layer][k], case["history"][k], case["tags"][k], strict=True):
            labels[REGIONS[r]][HISTORY[h]][y] += 1
            n += 1
        assert sum(sum(group.values()) for band in labels.values() for group in band.values()) == n
        days[case["day"]] = labels
    total = defaultdict(lambda: defaultdict(Counter))
    for coast in days.values():
        for r, group in coast.items():
            for h, stats in group.items():
                total[r][h].update(stats)
    return dict(threshold=float(threshold), by_day=days, combined=total)


def cutoff_at_recall(cases, target):
    count = 0
    score_roles = ((value, tag) for case in cases for value, tag in zip(case["score"], case["tags"]))
    order = sorted(score_roles, key=lambda x: -x[0])
    for cutoff, tied in groupby(order, key=lambda p: p[0]):
        count += sum(tag == "tp" for _, tag in tied)
        if count >= target:
            return cutoff
    raise ValueError("Target ship count exceeds observed search coverage")


def stats(cases, threshold):
    tally = Counter()
    for case in cases:
        tally.update(case["tags"][case["score"] >= threshold])
    return tally


def groups(cases, layer, split, cost, nearshore_repaired):
    ranked = defaultdict(list)
    granted = 0
    for case in cases:
        for ref_idx, ship_bit in case["ids"].items():
            if nearshore_repaired and case["refregion"][layer][ref_idx] != 0:
                granted |= ship_bit
        for i, score in enumerate(case["score"]):
            band = int(case["region"][layer][i])
            mask = case["ships"][i]
            if nearshore_repaired and band != 0:
                granted |= mask
                continue
            keys = dict(day=case["day"], region=band, history=int(case["history"][i]))
            group = tuple(keys[k] for k in split)
            ranked[group].append((float(score), bool(case[cost][i]), mask))
    return ranked, granted


def threshold_options(rows, grants):
    """Yield reachable-ship mask and count of forced alarms at every complete score tie."""
    yield 0, 0
    ships = 0
    cost = 0
    for _, tie in groupby(sorted(rows, key=lambda x: -x[0]), key=lambda x: x[0]):
        for _, forced, mask in tie:
            cost += forced
            ships |= mask & ~grants
        yield cost, ships


def efficient_options(rows, granted, budget):
    eligible = {0: 0}
    minimum = [0]
    prefix_mask = 0
    for cost, mask in threshold_options(rows, granted):
        if cost <= budget:
            eligible[cost] = mask
        size = mask.bit_count()
        if len(minimum) <= size:
            minimum.extend([cost] * (size + 1 - len(minimum)))
        prefix_mask = mask
    states = {}
    for cost, mask in sorted(eligible.items()):
        states.setdefault(mask, cost)
    return [(cost, mask) for mask, cost in states.items()], minimum, prefix_mask


def max_at_budget(states_by_group, grant, budget):
    """Allow one prediction to cover all associated vessels; de-duplicate the union."""
    states = [set() for _ in range(budget + 1)]
    states[0].add(grant)
    for group_options in states_by_group:
        updated = [set() for _ in range(budget + 1)]
        for paid, masks in enumerate(states):
            for added, covered in group_options:
                if paid + added <= budget:
                    updated[paid + added].update(mask | covered for mask in masks)
        states = updated
    return [max(mask.bit_count() for options in states[:b + 1] for mask in options)
            for b in range(budget + 1)]


def extra_at_target(costs_by_group, grants, target):
    """Dropping overlap between groups gives a lower bound on cost at the target."""
    remaining = max(0, target - grants)
    values = np.full(remaining + 1, np.inf)
    values[0] = 0
    for costs in costs_by_group:
        updated = np.full_like(values, np.inf)
        for ship_count, cost in enumerate(costs[:remaining + 1]):
            if ship_count:
                updated[ship_count:] = np.minimum(updated[ship_count:], values[:-ship_count] + cost)
            else:
                updated = np.minimum(updated, values + cost)
        values = updated
    return int(values[-1]) if np.isfinite(values[-1]) else None


def evaluate_groups(ranked, granted, budget, target):
    sets, costs, masks = zip(*(efficient_options(r, granted, budget) for r in ranked.values()))
    universe = 0
    for mask in masks:
        universe |= mask
    incidence = sum(mask.bit_count() for mask in masks)
    return dict(strata=len(ranked), granted_ships=granted.bit_count(),
                ships_upper_bound_by_budget=max_at_budget(sets, granted, budget),
                target_extra_lower_bound=extra_at_target(costs, granted.bit_count(), target),
                cross_group_possible_ship_incidences_in_excess_of_unique=incidence - universe.bit_count())


def main(data):
    history, inventory = catalogue()
    combined = defaultdict(list)
    all_refs, candidate_counts = defaultdict(int), {}
    for day in LATER:
        sets, affine, inverse = reference_sets(day, data)
        maps, aff, forward, _, _ = load_maps(day)
        assert affine == aff
        for scope in SCOPES:
            case = make_day(data, day, sets[scope], history, maps, forward, aff, inverse,
                            all_refs[scope], scope)
            all_refs[scope] += len(case["ids"])
            combined[scope].append(case)
            candidate_counts.setdefault(day, {})[scope] = len(case["score"])
    cut = get(POLAR / "thresholds.json")["locks"]["aligned"]["cal_recall80"]
    result = {}
    for scope, cases in combined.items():
        area = sum(c["area"] for c in cases)
        n_ship = sum(len(c["ids"]) for c in cases)
        target = (4 * n_ship + 4) // 5
        budget = int(area // 1000)
        hit_cut = cutoff_at_recall(cases, target)
        bounds = {}
        for layer in MAPS:
            breakdown = {"locked": summarize(cases, cut, layer),
                         "same_recall": summarize(cases, hit_cut, layer)}
            band_cases = (
                ("pooled", (), False), ("by_date", ("day",), False),
                ("by_date_and_shore", ("day", "region"), False),
                ("by_date_and_history", ("day", "history"), False),
                ("by_date_shore_and_history", ("day", "region", "history"), False),
                ("free_nearshore_by_date_and_history_offshore", ("day", "history"), True),
            )
            for name, split, repaired in band_cases:
                upper = {}
                for cost in ("forced", "definite"):
                    grouped, granted = groups(cases, layer, split, cost, repaired)
                    upper[cost] = evaluate_groups(grouped, granted, budget, target)
                breakdown[name] = upper
            bounds[layer] = breakdown
        result[scope] = dict(ships=n_ship, target=target, budget=budget, area_km2=area,
                             locked=stats(cases, cut), same_recall=stats(cases, hit_cut), maps=bounds)
    assert all_refs == dict(full_supported=165, external_supported=32)
    for scope, n, extra, target_extra in (("full_supported", 136, 631, 370),
                                          ("external_supported", 27, 59, 35)):
        asserts = result[scope]
        if asserts["locked"]["tp"] != n or sum(asserts["locked"].get(t, 0) for t in EXTRA_ROLES) != extra:
            raise AssertionError(f"{scope}: original locked counts differ")
        if sum(asserts["same_recall"].get(t, 0) for t in EXTRA_ROLES) != target_extra:
            raise AssertionError(f"{scope}: original same-recall counts differ")
    doc = dict(matching_radius_m=200, shore_band_m=2000, reference_history=inventory,
               candidate_counts_by_date=candidate_counts, formal_confirmation_scored=False, scopes=result)
    (HERE / "results.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    main(parser.parse_args().data)