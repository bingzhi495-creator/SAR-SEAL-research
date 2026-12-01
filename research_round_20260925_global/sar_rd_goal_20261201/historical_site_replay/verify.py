"""Independently replay distances, missed identities and the primary common-threshold bound."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from study import ARMS, HERE, LATER, calls, catalogue, get, put, reference_sets, scan, veto


def flags_by_matrix(points, history):
    tree, labels, days, permuted = history
    out = {a: [] for a in ARMS}
    for group in np.array_split(points, max(1, (len(points) + 255) // 256)):
        near = cdist(group, tree.data) <= 200
        out["original"].extend(np.zeros(len(group), dtype=bool))
        for lab, first, second in ((labels, "one_date", "two_dates"), (permuted, None, "shuffled_two_dates")):
            protect = near[:, lab != "nonship"].any(axis=1)
            voters = sum(near[:, (lab == "nonship") & (days == d)].any(axis=1).astype(int) for d in np.unique(days))
            if first:
                out[first].extend((voters >= 1) & ~protect)
            out[second].extend((voters >= 2) & ~protect)
    return {k: np.asarray(v) for k, v in out.items()}


def identities(dists, roles):
    seen, ctr = set(), Counter()
    for row in dists:
        near = np.flatnonzero(row <= 200)
        order = sorted(near, key=lambda i: (row[i], i))
        ships = [i for i in order if roles[i] == "ship"]
        new = next((k for k in ships if k not in seen), None)
        if new is not None:
            seen.add(new)
            role = "tp"
        elif ships:
            role = "duplicate"
        elif "uncertain" in roles[near]:
            role = "ignored"
        else:
            role = "explicit_nonship" if len(near) else "unmatched"
        ctr[role] += 1
    return seen, ctr


def run(data):
    scan.geolibs()
    hist, _ = catalogue()
    results = get(HERE / "replay.json")
    orig = get(HERE / "calibration.json")["locks"]["original"]["cal_recall80"]
    at = get(HERE / "bounds.json")["results"]
    day_results, events = {}, []
    granted, total = 0, 0
    for di, day in enumerate(LATER):
        day_results[day] = {}
        scopes, aff, inv = reference_sets(day, data)
        refs, _ = scopes["full_supported"]
        roles = np.array([k for k, _ in refs])
        positions = np.array([v for _, v in refs])
        raw, points = calls(data, day, "full", aff, inv)
        flags = flags_by_matrix(points, hist)
        primary = veto(hist, points)
        assert all(np.array_equal(flags[a], primary[a]) for a in ARMS)
        distances = cdist(points[raw[:, 0] >= orig], positions)
        selections = {a: identities(distances[~flags[a][raw[:, 0] >= orig]], roles) for a in ARMS}
        for a, (ship_ids, ctr) in selections.items():
            saved = results["by_date"][day]["full_supported"]["models"][a]["locked"]["original_recall80"]
            assert dict(ctr) == saved["breakdown"]
            baseline = selections["original"][0]
            day_results[day][a] = dict(both=len(ship_ids & baseline), lost=len(baseline-ship_ids),
                                       gained=len(ship_ids-baseline), veto_count_all=int(flags[a].sum()))
        # Make an independent event stream. Each unaffected call can grant every
        # nearby vessel; its mandatory cost follows directly from reference types.
        already = np.flatnonzero((roles == "ship") & (cdist(positions, hist[0].data).min(axis=1) <= 400))
        granted += len(already)
        total += int((roles == "ship").sum())
        for index in np.array_split(np.arange(len(raw)), max(1, (len(raw)+255)//256)):
            outside = cdist(points[index], hist[0].data).min(axis=1) > 200
            idx = index[outside]
            for score, ds in zip(raw[idx, 0], cdist(points[idx], positions)):
                inside = ds <= 200
                nonships_only = not (inside & (roles != "nonship")).any()
                select = np.flatnonzero(inside & (roles == "ship"))
                events.append((score, {(di, k) for k in select if k not in already},
                               int(nonships_only), int(nonships_only and inside.any())))
    events.sort(key=lambda ev: -ev[0])
    ship_set = set()
    f = m = 0
    first = None
    maximum = granted
    for i, (s, ids, a, n) in enumerate(events):
        ship_set.update(ids)
        f += a
        m += n
        if i+1 < len(events) and events[i+1][0] == s:
            continue
        size = len(ship_set) + granted
        if f <= 3:
            maximum = max(maximum, size)
        if size * 5 >= 4 * total and first is None:
            first = dict(min_extra_at_target=f, explicit_at_that_cut=m, unmatched_at_that_cut=f-m)
    expect = at["full_supported"]["200"]["common_threshold"]
    assert first and all(expect[k] == v for k, v in first.items())
    assert maximum == expect["ship_upper_bound_at_budget"] and granted == expect["grants_from_history_alone"]
    put(HERE / "verification.json", dict(checked_all_full_bank_history_flags=True, independent_identity_replay=True,
        independent_primary_common_threshold_bound=True, original_threshold_by_date=day_results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    run(p.parse_args().data)
