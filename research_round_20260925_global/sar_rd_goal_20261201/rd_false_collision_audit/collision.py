"""Audit score collisions and repeated attribution in ordinary development RD candidates."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent
sys.path.insert(0, str(PUBLIC / "older_rd_candidate_replay"))
from replay import core, calls, xyz, grid
sys.path.insert(0, str(PUBLIC / "candidate_background_control"))
from fit_and_score import audit as early_audit

EARLY = ("20200719", "20200724")
LATER = ("20200824", "20200910")
LOCK = PUBLIC / "dense_polar_channels" / "thresholds.json"
EDGES = np.array([0., .005, .02, .05, .10, .25])
BINS = ("exact", "(0,.005]", "(.005,.02]", "(.02,.05]",
        "(.05,.10]", "(.10,.25]", ">.25")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(data, day):
    if day in EARLY:
        events, _, _ = early_audit.geometry(day, data)
        references = [(r["role"], r["xyz"]) for r in events]
        allowed = np.array([r["valid_loss"] for r in events], bool)
        with np.load(data / "peak_aligned_identity" / f"{day}_blind.npz", allow_pickle=False) as z:
            candidates = z["calls"]
        affine, inverse = grid(day)
        area = None
    else:
        scopes, affine, inverse = core.reference_sets(day, data)
        references, area = scopes["full_supported"]
        allowed = np.ones(len(references), bool)
        candidates = calls(data, day, "full")
    alarms = xyz(candidates, inverse, affine)
    assert np.all(candidates[1:, 0] <= candidates[:-1, 0])
    return candidates[:, 0].astype("f8"), alarms, references, allowed, area


def associate(scores, alarms, refs):
    positions = np.stack([pos for _, pos in refs])
    points = np.stack([pos for _, pos, _ in alarms])
    kinds = np.array([role for role, _ in refs])
    neighbors = cKDTree(positions).query_ball_point(points, 200.)
    used = set()
    tags, chosen, possibilities = [], [], []
    for point, near in zip(points, neighbors, strict=True):
        order = sorted(near, key=lambda j: (np.linalg.norm(point - positions[j]), j))
        ship = [j for j in order if kinds[j] == "ship"]
        new = next((j for j in ship if j not in used), None)
        possible = ()
        if new is not None:
            used.add(new)
            tag, event = "tp", new
        elif ship:
            tag, event = "duplicate", -1
        elif "uncertain" in kinds[order]:
            tag, event = "ignored", -1
        elif order:
            assert (kinds[order] == "nonship").all()
            tag, event = "explicit_nonship", order[0]
            possible = tuple(order)
        else:
            tag, event = "unmatched", -1
        tags.append(tag)
        chosen.append(event)
        possibilities.append(possible)
    from score_ground import mark_scene
    prior, merged = mark_scene(refs, alarms)
    assert merged == 0
    np.testing.assert_array_equal([row[0] for row in prior], scores)
    np.testing.assert_array_equal([row[1] for row in prior], tags)
    return np.asarray(tags), np.asarray(chosen), neighbors, possibilities


def bounds(choices):
    # Enumerate possible distinct-object counts separately within disjoint reference groups.
    groups = {}
    for index, options in enumerate(choices):
        keys = {groups[j] for j in options if j in groups}
        key = min(keys, default=index)
        for j in list(groups):
            if groups[j] in keys:
                groups[j] = key
        for j in options:
            groups[j] = key
    components = defaultdict(list)
    for options in choices:
        components[groups[options[0]]].append(options)
    low, high = 0, 0
    for options in components.values():
        possible = {frozenset()}
        for ids in options:
            possible = {s | {j} for s in possible for j in ids}
        low += min(map(len, possible))
        high += max(map(len, possible))
    return [low, high]


def cutoff(scores, tags, target):
    index = np.flatnonzero(np.cumsum(tags == "tp") == target)[0]
    return float(scores[index])


def select_summary(scene, selected):
    scores, roles, ids, alternatives = scene
    counts = Counter(roles[selected])
    explicit = np.flatnonzero(selected & (roles == "explicit_nonship"))
    nearest = Counter(ids[explicit])
    allowed = [alternatives[i] for i in explicit]
    possible = bounds(allowed)
    unique = len(nearest)
    assert possible[0] <= unique <= possible[1]
    return dict(total_alarms=int(selected.sum()), alarm_roles=counts,
        distinct_nonship_nearest=unique, repeated_nonship_alarms=len(explicit)-unique,
        nonship_objects_with_multiple_alarms=sum(n > 1 for n in nearest.values()),
        only_candidate_assignment_objects=len({k[0] for k in allowed if len(k) == 1}),
        nonship_alarms_with_multiple_eligible_objects=sum(len(k) > 1 for k in allowed),
        distinct_nonship_over_all_legal_assignments_bounds=possible)


def peaks(scene, selected):
    scores, roles, ids, _ = scene
    known = {"tp": {}, "explicit_nonship": {}}
    for i in np.flatnonzero(selected):
        if roles[i] in known:
            known[roles[i]].setdefault(ids[i], scores[i])
    return tuple(np.array(list(p.values()), dtype="f8") for p in known.values())


def nearest(other, point):
    other = np.sort(other)[::-1]
    return other[np.argmin(np.abs(point[:, None] - other[None]), axis=1)]


def distribution(delta):
    bins = np.searchsorted(EDGES, np.abs(delta), side="left")
    return {label: dict(count=int((bins == i).sum()), nonship_higher=int(((bins == i) & (delta > 0)).sum()),
                        nonship_lower=int(((bins == i) & (delta < 0)).sum()))
            for i, label in enumerate(BINS)}


def margins(ship, negative):
    if not len(ship) or not len(negative):
        return dict(ship_peaks=len(ship), nonship_peaks=len(negative), available=False)
    outranked = (negative[:, None] > ship[None]).sum(axis=1)
    return dict(ship_peaks=len(ship), nonship_peaks=len(negative), available=True,
        ship_to_closest_nonship=distribution(nearest(negative, ship) - ship),
        nonship_to_closest_ship=distribution(negative - nearest(ship, negative)),
        nonship_outranks_any_ship=int((outranked > 0).sum()),
        nonship_outranks_at_least_one_tenth_of_ships=int((10*outranked >= len(ship)).sum()),
        nonship_outranks_at_least_half_of_ships=int((2*outranked >= len(ship)).sum()),
        nonship_outranks_all_ships=int((outranked == len(ship)).sum()))


def endpoints(scene, threshold):
    score = scene[0]
    return dict(threshold=threshold, strictly_before=select_summary(scene, score > threshold),
                including_whole_group=select_summary(scene, score >= threshold),
                tied_group=select_summary(scene, score == threshold))


def run(data):
    sha = digest(LOCK)
    locks = read(LOCK)["locks"]["aligned"]
    work, train = {}, {}
    for day in EARLY + LATER:
        scores, alarms, refs, admission, area = load(data, day)
        roles, ids, near, alt = associate(scores, alarms, refs)
        scene = (scores, roles, ids, alt)
        if day in EARLY:
            sole = np.array([len(r) == 1 and admission[r[0]] for r in near], bool)
            train[day] = margins(*peaks(scene, sole))
            expected = read(PUBLIC / "peak_aligned_identity" / "training.json")["shared_fit_strata"][day]
            assert expected == dict(ship=train[day]["ship_peaks"], nonship=train[day]["nonship_peaks"])
        else:
            b = Counter(k for k, _ in refs)
            work[day] = (scene, b, area)
    values = np.concatenate([scene[0] for scene, _, _ in work.values()])
    tags = np.concatenate([scene[1] for scene, _, _ in work.values()])
    rank = np.argsort(-values, kind="stable")
    shared = cutoff(values[rank], tags[rank], 132)
    out = dict(formal_confirmation="unscored", frozen_thresholds_sha256=sha, same_132_threshold=shared,
               early_training=train, late_development={})
    for day, (scene, roles, area) in work.items():
        needed = (4 * roles["ship"] + 4) // 5
        by_day = cutoff(scene[0], scene[1], needed)
        r = dict(reference_roles=roles, area_km2=area, candidate_count=len(scene[0]),
                 margins_all_peaks=margins(*peaks(scene, np.ones(len(scene[0]), bool))),
                 margins_at_same_132=margins(*peaks(scene, scene[0] >= shared)),
                 day_first_recall80=endpoints(scene, by_day),
                 pooled_first_recall80=endpoints(scene, shared),
                 locked={name: endpoints(scene, t) for name, t in locks.items()})
        previous = read(PUBLIC / "dense_identity_heads" / f"scores_{day}.json")["models"]["ordinary"]["full_supported"]
        for name in locks:
            p = previous["locked"][name]
            assert p["breakdown"] == r["locked"][name]["including_whole_group"]["alarm_roles"]
        assert previous["ranking"]["first_group_at_recall80"]["breakdown"] == r["day_first_recall80"]["including_whole_group"]["alarm_roles"]
        out["late_development"][day] = r
    ordinary = read(PUBLIC / "dense_identity_heads" / "pooled.json")["full_supported"]["models"]["ordinary"]
    correct = ordinary["ranking"]["first_group_at_recall80"]
    assert shared == correct["threshold"]
    total = Counter()
    for scene in out["late_development"].values():
        total.update(scene["pooled_first_recall80"]["including_whole_group"]["alarm_roles"])
    assert total == correct["breakdown"] and sha == digest(LOCK)
    (HERE / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    run(parser.parse_args().data)
